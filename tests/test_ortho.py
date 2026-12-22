# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""Orthographic cameras (CamState.ortho): parallel lines of sight, the view from infinity."""

import math

import numpy as np
import pytest

from plouf.kernels.sph import kernel_column
from plouf.path.camera import CamState, depth, pixel_size, project, ray, stereo_eyes
from plouf.path.campath import DEFAULT_LOOK, CameraPath, Keyframe
from plouf.scenes.native import sph

NX, NY = 96, 64


def cam(**kw):
    return CamState(**{**dict(pos=[1.0, -6.0, 2.0], target=[0.1, 0.0, -0.1], up=[0, 0, 1], fov=30, ortho=True), **kw})


def from_infinity(st, k=1e4):
    """The perspective camera k times farther, its fov reduced to keep the frame height at the target."""
    far = st.copy()
    far.ortho = False
    far.pos = st.target + (st.pos - st.target) * k
    far.fov = 2 * math.degrees(math.atan(math.tan(math.radians(st.fov) / 2) / k))
    return far


def cloud(n=300, seed=2):
    rng = np.random.default_rng(seed)
    return rng.normal(scale=0.6, size=(n, 3)), 10 ** rng.uniform(-1.5, 0.3, n), rng.uniform(0.5, 2, n)


def test_project_is_the_limit_from_infinity_and_ray_its_inverse():
    st = cam(shift=0.1)
    pts = np.random.default_rng(0).normal(scale=3, size=(50, 3))
    sx, sy, z = project(st, pts, NX, NY)
    fx, fy, _ = project(from_infinity(st), pts, NX, NY)
    np.testing.assert_allclose(sx, fx, atol=0.02)
    np.testing.assert_allclose(sy, fy, atol=0.02)
    assert (z == st.distance).all()  # one scale for all, nothing behind the camera
    behind = st.pos - 5 * st.basis()[0]
    assert depth(st, behind) == pytest.approx(-5) and np.isfinite(project(st, behind[None], NX, NY)[0]).all()
    for ortho in (True, False):
        st.ortho = ortho
        o, d = ray(st, 20.0, 50.0, NX, NY)
        x, y, _ = project(st, (o + 3.0 * d)[None], NX, NY)
        assert (x[0], y[0]) == pytest.approx((20, 50))


@pytest.mark.parametrize("shift", [0.0, 0.25])
def test_columns_match_the_kernels_integrated_along_parallel_lines(shift):
    """Brute force, every particle's kernel at its distance to each pixel's line; some particles are behind the camera."""
    st = cam(shift=shift)
    pos, h, m = cloud()
    pos[:20] += st.pos - 2 * st.basis()[0]
    h = np.maximum(h, 0.2)  # point sampled (h above NORM_BELOW px)
    assert h.min() / pixel_size(st, st.distance, NY) > sph.NORM_BELOW
    _, r, u = st.basis()
    ps = pixel_size(st, st.distance, NY)
    X = (np.arange(NX) + 0.5 - NX / 2 + shift * NX / 2) * ps
    Y = (NY / 2 - np.arange(NY) - 0.5) * ps
    rel = pos - st.pos
    ref = np.zeros((NY, NX))
    for p, hi, mi in zip(rel, h, m):
        ref += mi / hi**2 * kernel_column(np.hypot(X[None, :] - p @ r, Y[:, None] - p @ u) / hi)
    np.testing.assert_allclose(sph.column_render(pos, h, m, st, NX, NY), ref, atol=0.005 * ref.max())
    den, num = sph.column_render(pos, h, m, st, NX, NY, values=np.full(len(pos), 3.0))
    np.testing.assert_allclose(num, 3 * den, rtol=1e-5, atol=1e-6 * ref.max())


def test_columns_are_the_limit_of_perspective_from_infinity():
    st = cam()
    pos, h, m = cloud()
    a = sph.column_render(pos, h, m, st, NX, NY)
    b = sph.column_render(pos, h, m, from_infinity(st), NX, NY)
    np.testing.assert_allclose(a, b, atol=2e-3 * a.max())


@pytest.mark.parametrize("h", [1e-4, 0.05, 0.4])
@pytest.mark.parametrize("y", [-20.0, 0.0, 20.0])
def test_a_particle_has_the_same_size_and_mass_at_any_depth(h, y):
    st = cam(pos=[0, -6, 0], target=[0, 0, 0])
    img = sph.column_render(np.array([[0.1, y, 0.07]]), np.array([h]), 2.5, st, 320, 180)
    assert img.sum() * pixel_size(st, 6.0, 180) ** 2 == pytest.approx(2.5, rel=5e-3)
    at_target = sph.column_render(np.array([[0.1, 0.0, 0.07]]), np.array([h]), 2.5, st, 320, 180)
    np.testing.assert_allclose(img, at_target, atol=1e-9 * img.max())


def test_slice_is_the_same_in_both_projections():
    """A slice's plane faces the camera: at one depth, there is no perspective on it."""
    pos, h, m = cloud()
    st = cam(slice=True)
    a = sph.slice_render(pos, h, m, st, NX, NY)
    st.ortho = False
    np.testing.assert_allclose(a, sph.slice_render(pos, h, m, st, NX, NY), rtol=1e-9)


def test_star_extinction_counts_everything_in_front_of_the_star():
    st = cam(pos=[0, -6, 0], target=[0, 0, 0])
    pos = np.array([[0, -20.0, 0], [0, -3, 0], [0, 3, 0]])  # behind the camera, in front of the star, behind the star
    got = sph.column_to_points(pos, np.full(3, 0.3), np.array([1.0, 10.0, 100.0]), st, np.array([[0.0, 0, 0], [0, 9, 0]]))
    c = kernel_column(0.0) / 0.3**2
    np.testing.assert_allclose(got, [11 * c, 111 * c], rtol=1e-3)


def test_star_brightness_does_not_depend_on_the_depth_nor_the_zoom():
    """Every star as from STAR_ORTHO_DISTANCE_PC, whatever the code unit."""
    from plouf.constants import STAR_ORTHO_DISTANCE_PC
    from plouf.render.stars import StarLight

    sl = StarLight()
    st = cam()
    lum, _ = sl.luminosities(np.array([8.0, 8.0]))
    pts = np.array([st.target, st.target + 50 * st.basis()[0]])
    F = sl.fluxes(st, pts, lum, None, 1.0)
    st.zoom(0.01)
    np.testing.assert_array_equal(sl.fluxes(st, pts, lum, None, 1e-3), F)
    at_10pc = CamState(pos=[0, -STAR_ORTHO_DISTANCE_PC, 0], target=[0, 0, 0], up=[0, 0, 1])
    np.testing.assert_allclose(F, np.repeat(sl.fluxes(at_10pc, np.zeros((1, 3)), lum[:1], None, 1.0), 2, axis=0), rtol=1e-12)


@pytest.mark.parametrize("shift", [0.0, 0.25])
def test_proxy_shows_the_same_view(shift):
    """The instant view against the real render: the same mass, at the same place, particles behind the camera too."""
    from plouf.render.proxy import splat_column, splat_sph

    st = cam(shift=shift)
    pos, h, _ = cloud(4000)
    pos, h = pos * 0.6, np.full(4000, 0.1)
    pos[:1000] -= 12 * st.basis()[0]
    ref = sph.column_render(pos, h, 1.0, st, NX, NY)
    ys, xs = np.mgrid[0:NY, 0:NX]
    for img in (splat_sph(pos.astype("f4"), h.astype("f4"), 1.0, st, NX, NY), splat_column(pos, 1.0, st, NX, NY)):
        assert img.sum() == pytest.approx(ref.sum(), rel=0.02)
        for g in (xs, ys):
            assert (img * g).sum() / img.sum() == pytest.approx((ref * g).sum() / ref.sum(), abs=0.3)


def test_stereo_eyes_turn_around_the_target():
    """Zero parallax at the target, the same signs as in perspective in front and behind, no vertical disparity."""
    st = cam()
    d = st.basis()[0]
    pts = np.array([st.target, st.target + 2 * d, st.target - 2 * d])
    for ortho in (True, False):
        st.ortho = ortho
        left, right = stereo_eyes(st, 6.0, NX, NY)
        (lx, ly, _), (rx, ry, _) = (project(e, pts, NX, NY) for e in (left, right))
        disparity = rx - lx
        assert abs(disparity[0]) < 1.0 and disparity[1] > 0.5 and disparity[2] < -0.5
        np.testing.assert_allclose(ly, ry, atol=1e-6)


def test_switched_at_keys_and_saved(tmp_path):
    def key(t, ortho):
        return Keyframe(t, CamState(pos=[t, -10, 0], target=[0, 0, 0], up=[0, 0, 1], ortho=ortho))

    p = CameraPath(keyframes=[key(0, False), key(1, True), key(2, False)])
    assert [p.evaluate(t).ortho for t in (0, 0.5, 1, 1.5, 2)] == [False, False, True, True, False]
    p.save(tmp_path / "p.json")
    assert [k.state.ortho for k in CameraPath.load(tmp_path / "p.json").keyframes] == [False, True, False]
    assert "ortho" not in p.keyframes[0].state.to_dict()  # perspective: as before
    assert not p.keyframes[0].state.same_view(cam(pos=[0, -10, 0], target=[0, 0, 0], fov=45))


def test_frame_height_is_the_scale():
    st = cam()
    h, fov, d = st.frame_height, st.fov, st.basis()[0]
    assert h == pytest.approx(pixel_size(st, st.distance, NY) * NY)
    st.zoom(0.5)
    assert st.frame_height == pytest.approx(h / 2) and st.fov == fov  # the fov waits for the perspective
    st.frame_height = 7.0
    assert st.frame_height == pytest.approx(7.0)
    np.testing.assert_allclose(st.basis()[0], d, atol=1e-12)
    st.ortho = False
    st.zoom(0.5)
    assert st.fov == fov / 2


def test_frame_height_is_what_is_interpolated():
    """Keys of the same frame height hold it between them, whatever their fov and distance; others go monotonically."""

    def key(t, fov, height):
        st = cam(fov=fov)
        st.frame_height = height
        return Keyframe(t, st)

    p = CameraPath(keyframes=[key(0, 20, 3.0), key(1, 90, 3.0), key(2, 40, 1.0)])
    hs = [p.evaluate(t).frame_height for t in np.linspace(0, 2, 41)]
    np.testing.assert_allclose(hs[:21], 3.0, rtol=1e-6)
    assert (np.diff(hs[20:]) < 0).all() and hs[-1] == pytest.approx(1.0)
    for k in p.keyframes:
        k.state.ortho = False
    p.invalidate()
    assert p.evaluate(0.5).frame_height != pytest.approx(3.0, rel=0.01)  # perspective: fov and distance, as before


def test_an_engine_of_perspective_columns_leaves_it_to_native(sim, monkeypatch):
    import plouf.scenes as scenes
    from plouf.render.frame import FrameRenderer

    class PerspectiveOnly(sph.NativeSPHScene):
        name = "perspective"
        orthographic = False

        def column(self, state, *a, **k):
            assert not state.ortho
            return super().column(state, *a, **k)

        def column_to_points(self, origin, pts, state=None, check=None):
            assert not state.ortho
            return super().column_to_points(origin, pts, state, check)

    monkeypatch.setattr(sph, "PerspectiveOnly", PerspectiveOnly, raising=False)
    monkeypatch.setitem(scenes.SCENES, ("perspective", "sph"), ("native.sph", "PerspectiveOnly"))
    st = cam(clim=(-7, -3))
    look = dict(DEFAULT_LOOK, sinks="cluster")
    imgs = []
    for engine in ("perspective", "native"):
        sc = scenes.LayerScenes(engine)
        sc.load(sim.dumps[1])
        imgs.append(FrameRenderer(sc).render(st, NX, NY, look))
    np.testing.assert_array_equal(*imgs)
    st.ortho = False
    assert (FrameRenderer(sc).render(st, NX, NY, look) != imgs[0]).any()
