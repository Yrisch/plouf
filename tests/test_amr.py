# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""The renderer of AMR cells (scenes/native/amr.py, kernels/amr.py), against integrals along the rays written here in numpy."""

import numpy as np
import pytest
from ramses import leaves, octree, write_output

from plouf.path.camera import CamState, pixel_size, project, ray
from plouf.scenes.native import amr


@pytest.fixture(scope="module")
def grid():
    """Leaves of 4 levels in the unit box (centres, widths), and densities over 3 decades."""
    pos, level = leaves(octree(lambda x, level: np.linalg.norm(x - [0.4, 0.5, 0.6], axis=-1) < 0.5**level * 1.5, 3, 6))
    return pos, 0.5**level, 10 ** np.random.default_rng(0).uniform(-1, 2, len(pos))


def camera(ortho=False, distance=2.0, direction=(0.4, 0.8, -0.45), target=(0.45, 0.5, 0.55), **kw):
    d = np.array(direction) / np.linalg.norm(direction)
    return CamState(pos=np.array(target) - distance * d, target=list(target), up=[0, 0, 1], fov=40, ortho=ortho, **kw)


def pixel_rays(state, nx, ny, at=None):
    """(starts, unit directions), (n, 3) each, of the lines through the pixel centres (at: these ones), row by row; from the camera (orthographic: far behind it)."""
    d, r, u = state.basis()
    y, x = np.mgrid[:ny, :nx].reshape(2, -1) + 0.5 if at is None else at + 0.5
    size = 2 * np.tan(np.radians(state.fov) / 2) / ny
    side = ((x - nx / 2 * (1 - state.shift)) * size)[:, None] * r + ((ny / 2 - y) * size)[:, None] * u
    if state.ortho:
        return state.pos + side * state.distance - 100 * d, np.broadcast_to(d, side.shape)
    way = d + side
    return np.broadcast_to(state.pos, side.shape), way / np.linalg.norm(way, axis=1)[:, None]


def along(pos, width, density, start, way, last=np.inf):
    """(n,) integrals of the density along start + t way, 0 < t < last: each cell's entry and exit through its three pairs of faces."""
    out = np.zeros(len(start))
    last = np.broadcast_to(last, out.shape)
    for k in range(0, len(start), 512):
        o, d = start[k : k + 512, None], way[k : k + 512, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            a, b = (pos - width[:, None] / 2 - o) / d, (pos + width[:, None] / 2 - o) / d
        t0 = np.maximum(np.minimum(a, b).max(axis=2), 0)
        t1 = np.minimum(np.maximum(a, b).min(axis=2), last[k : k + 512, None])
        out[k : k + 512] = np.maximum(t1 - t0, 0) @ density
    return out


def averaged(cells, state, n, f):
    """The (n, n) picture of the cells with f x f rays per pixel."""
    return along(*cells, *pixel_rays(state, n * f, n * f)).reshape(n, f, n, f).mean(axis=(1, 3))


def test_the_rays_are_those_of_the_camera():
    for st in (camera(shift=0.3), camera(ortho=True, shift=-0.2)):
        o, d = ray(st, 7.5, 3.5, 20, 10)
        (start,), (way,) = pixel_rays(st, 20, 10, np.array([[3], [7]]))
        np.testing.assert_allclose(way, d, atol=1e-15)
        np.testing.assert_allclose(np.cross(start - o, d), 0, atol=1e-12)  # the same line


@pytest.mark.parametrize("kw", [{}, {"shift": 0.25}, {"ortho": True}, {"ortho": True, "shift": 0.25}, {"distance": 0.02}, {"distance": 0.3, "direction": (0, 1, 0)}])
def test_columns_are_the_integral_along_each_ray(grid, kw):
    """From outside, among the cells (some across the plane of the camera) and along the axes of the grid."""
    pos, width, density = grid
    st, nx, ny = camera(**kw), 1200, 900
    st.fov = 60 if "distance" in kw else 30  # one ray per pixel is enough for all the cells
    x = pos[:, 0]
    at = np.random.default_rng(5).integers(0, [[ny], [nx]], (2, 400))
    rays = pixel_rays(st, nx, ny, at)
    ref, ref_x = along(*grid, *rays), along(pos, width, density * x, *rays)
    assert np.count_nonzero(ref) > 100
    column, integral = amr.column_render(*grid, st, nx, ny, values=x)
    np.testing.assert_allclose(column[tuple(at)], ref, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(integral[tuple(at)], ref_x, rtol=1e-9, atol=1e-12)
    np.testing.assert_array_equal(amr.column_render(*grid, st, nx, ny), column)


@pytest.mark.parametrize("ortho", [False, True])
def test_small_cells_are_averaged_over_the_pixels(grid, ortho):
    """The same picture as many rays per pixel would give, whatever the sizes of the cells on screen (here 0.4 to 3 px)."""
    st, n = camera(ortho), 16
    st.fov = 32
    w = grid[1] / pixel_size(st, 2.0, n)
    assert w.min() < 0.5 < 1.5 < w.max()
    ref = averaged(grid, st, n, 12)
    im = amr.column_render(*grid, st, n, n)
    np.testing.assert_allclose(im, ref, atol=0.03 * ref.max())
    assert np.abs(im - ref).mean() < 0.01 * ref.mean()


@pytest.mark.parametrize("px", [1e-3, 0.24, 0.26, 0.99, 1.7, 2.3, 5.0, 9.0, 40.0])
def test_a_cell_keeps_its_mass_at_any_size(px):
    """And its place, wherever it falls between the pixel centres."""
    rng = np.random.default_rng(1)
    st, n = camera(ortho=True), 80
    for _ in range(5):
        width = px * pixel_size(st, st.distance, n)
        pos = st.target + rng.uniform(-0.5, 0.5, 3) * pixel_size(st, st.distance, n) * 5
        im = amr.column_render(pos[None], np.array([width]), np.ones(1), st, n, n)
        assert im.sum() * pixel_size(st, st.distance, n) ** 2 == pytest.approx(width**3, rel=1e-9 if px < 0.25 else 0.12)
        ys, xs = np.mgrid[:n, :n] + 0.5
        sx, sy, _ = project(st, pos, n, n)
        assert abs((im * xs).sum() / im.sum() - sx) < 0.5 and abs((im * ys).sum() / im.sum() - sy) < 0.5


@pytest.mark.parametrize("direction", [(0, 1, 0), (0.4, 0.8, -0.45)])
@pytest.mark.parametrize("level", [2, 4, 5, 6])
def test_a_uniform_grid_is_uniform(level, direction):
    """No moire: cells of any size on screen (0.4 to 7 px) add up to the depth of the box; two sizes of cells beside each other too."""
    n = 2**level
    c = (np.indices((n, n, n)).reshape(3, -1).T + 0.5) / n
    st = camera(ortho=True, direction=direction, target=(0.5, 0.5, 0.5))
    nx = 40
    ref = averaged((np.full((1, 3), 0.5), np.ones(1), np.ones(1)), st, nx, 8)  # the box, one cell
    seen = ref > 0
    inside = np.all([np.roll(seen, (i, j), (0, 1)) for i in (-1, 0, 1) for j in (-1, 0, 1)], axis=0)  # not its outline
    split = c[:, 0] < 0.5
    small = np.concatenate([c[split] + s / (4 * n) for s in np.array(np.meshgrid(*[[-1, 1]] * 3)).reshape(3, -1).T])
    mixed = np.concatenate([c[~split], small]), np.r_[np.full((~split).sum(), 1 / n), np.full(len(small), 0.5 / n)]
    for pos, width in ((c, np.full(len(c), 1 / n)), mixed):
        im = amr.column_render(pos, width, np.ones(len(pos)), st, nx, nx)
        error = im[inside] / ref[inside] - 1
        assert np.abs(error).max() < 0.05 and error.std() < 0.004 and abs(error.mean()) < 0.003


def test_orthographic_columns_are_the_limit_of_perspective(grid):
    a = amr.column_render(*grid, camera(ortho=True), 40, 40)
    far = camera(distance=2e4)
    far.fov = 2 * np.degrees(np.arctan(np.tan(np.radians(20)) * 1e-4))
    np.testing.assert_allclose(amr.column_render(*grid, far, 40, 40), a, rtol=0.01, atol=1e-3 * a.max())


@pytest.mark.parametrize("kw", [{}, {"shift": 0.3, "direction": (0, 0, -1)}, {"ortho": True}])
def test_a_slice_is_the_cell_at_each_pixel(grid, kw):
    pos, width, density = grid
    st, nx, ny = camera(slice=True, **kw), 40, 30
    if kw.get("direction"):
        st.up = np.array([0.0, 1.0, 0.0])
    d = st.basis()[0]
    o, way = pixel_rays(st, nx, ny)
    p = o + way * (((st.target - o) @ d) / (way @ d))[:, None]
    there = np.all(np.abs(pos - p[:, None]) <= width[:, None] / 2, axis=2)  # (pixels, cells)
    assert there.sum(axis=1).max() == 1
    ref = np.array([there @ density, there @ (density * width)])
    im = np.array(amr.slice_render(*grid, st, nx, ny, values=width))
    np.testing.assert_allclose(im, ref.reshape(2, ny, nx))
    np.testing.assert_array_equal(amr.slice_render(*grid, st, nx, ny), im[0])
    assert 100 < np.count_nonzero(ref[0]) < nx * ny


@pytest.mark.parametrize("ortho", [False, True])
def test_columns_to_points(grid, ortho):
    """What dims a star: the cells between it and the camera."""
    pts = np.random.default_rng(2).uniform(-0.2, 1.2, (20, 3))
    st = camera(ortho, distance=0.6)
    d = st.basis()[0]
    got = amr.column_to_points(*grid, st, pts)
    start = pts - 100 * d if ortho else np.broadcast_to(st.pos, pts.shape)
    length = np.linalg.norm(pts - start, axis=1)
    ref = along(*grid, start, (pts - start) / length[:, None], length)
    if not ortho:
        ref[(pts - st.pos) @ d <= 0] = 0  # behind the camera
    np.testing.assert_allclose(got, ref, rtol=1e-9, atol=1e-12)
    assert np.count_nonzero(got) > 5 and len(amr.column_to_points(*grid, st, np.zeros((0, 3)))) == 0


def test_the_threads_change_nothing(grid):
    import numba

    st = camera()
    n = numba.get_num_threads()
    ref = amr.column_render(*grid, st, 90, 70), amr.slice_render(*grid, st, 90, 70)
    try:
        numba.set_num_threads(1)
        one = amr.column_render(*grid, st, 90, 70), amr.slice_render(*grid, st, 90, 70)
    finally:
        numba.set_num_threads(n)
    np.testing.assert_array_equal(ref, one)


def test_a_render_can_be_dropped(grid):
    from plouf.scenes import Cancelled

    def check():
        raise Cancelled

    for render in (amr.column_render, amr.slice_render):
        with pytest.raises(Cancelled):
            render(*grid, camera(), 20, 20, check)


def flow(x, level):
    """density: 1, and 1e-9 for y > 0.75 (a void); velocity, pressure."""
    rho = np.where(x[:, 1] > 0.75, 1e-9, 1.0)
    return [rho, x[:, 0], 0 * x[:, 0], 0 * x[:, 0], rho * (2 + x[:, 2])]


def test_the_scene_of_a_ramses_output(tmp_path):
    """Gas and dark matter of one output, in one frame; the gas is the main layer."""
    from plouf.path.campath import DEFAULT_LOOK, normalize_look
    from plouf.render.frame import FrameRenderer
    from plouf.scenes import make_scene

    rng = np.random.default_rng(3)
    dm = [*rng.random((3, 500)), *np.zeros((3, 500)), np.full(500, 1e-3), np.arange(1, 501, dtype="<i4"), np.full(500, 3, "<i4")]
    out = write_output(tmp_path, 1, octree(lambda x, level: x[..., 0] < 0.5, 3, 5), flow, dm, boxlen=2.0)
    sc = make_scene("native")
    sc.load(out, None, ["dark_matter"])
    assert sc.main == "gas" and sc.kind == "amr" and sc.has("dark_matter")
    st = camera(ortho=True, distance=5.0, target=(1, 1, 1))
    area = pixel_size(st, st.distance, 60) ** 2
    assert sc.column(st, 60, 60).sum() * area == pytest.approx(0.75 * 8, rel=0.01)
    front = camera(ortho=True, distance=2.0, direction=(0, 1, 0), target=(1, 1, 1))
    x = 1 + (np.arange(60) + 0.5 - 30) * pixel_size(front, 2.0, 60)
    inside = (x > 0.1) & (x < 1.9)
    np.testing.assert_allclose(sc.column(front, 60, 60, quantity="velocity_x")[30, inside], x[inside] / 2, atol=1 / 16 + 1e-9)  # half a cell
    front = camera(ortho=True, distance=2.0, direction=(0, 1, 0), target=(1, 1.8, 1), slice=True)  # in the void: thin, not empty
    im = sc.column(front, 60, 60, quantity="pressure")
    assert np.isfinite(im[30, inside]).all() and np.isnan(sc.column(CamState(pos=[0, -9, 0], target=[0, -5, 0], up=[0, 0, 1], slice=True), 9, 9, quantity="pressure")).all()
    look = normalize_look({**DEFAULT_LOOK, "layers": {"gas": {"show": True}, "dark_matter": {"show": True, "cmap": "viridis"}}})
    rgb = FrameRenderer(sc).render(st, 60, 60, look)
    assert np.asarray(rgb).shape[:2] == (60, 60) and np.ptp(np.asarray(rgb)) > 50


# ---------------------------------------------------------------------- the preview (data/previews/amr.py)


def cells_dump(pos, width, density):
    """A dump of these cells, whatever wrote them."""
    from plouf.data.model import Dump, Field, Layer

    q = {"pos": pos, "size": width, "mass": density * width**3, "alive": np.ones(len(pos), bool), "density": density}
    gas = Layer("gas", "amr", len(pos), {"density": Field("density", "<f8", (-3, 1, 0)), "x_": Field("x_", "<f8")},
                lambda names, at: {"density": density, "x_": pos[:, 0]}, {}, lambda what, at=None: {w: q[w] for w in what}, tuple(q))  # fmt: skip
    return Dump("cells", "made up", 0.0, {"udist": 1.0, "umass": 1.0, "utime": 1.0}, {"gas": gas})


@pytest.fixture(scope="module")
def fine():
    """A finer grid: 6 levels, dense where it is fine."""
    pos, level = leaves(octree(lambda x, level: np.linalg.norm(x - [0.4, 0.5, 0.6], axis=-1) < 0.5**level * 3, 3, 8))
    return pos + [5.0, -3.0, 0.0], 0.5**level, 1 / (0.01 + np.linalg.norm(pos - [0.4, 0.5, 0.6], axis=1)) ** 2


@pytest.mark.parametrize("n", [100, 1000, 3000])
def test_the_preview_is_a_coarser_grid(fine, n):
    """At most n cells, blocks of the octree (each cell of the dump in one of them), light ones; with the mass of the dump."""
    from plouf.data.previews.amr import merged, octree_keys, preview

    pos, width, density = fine
    mass = density * width**3
    assert len(pos) > 3000
    keys, root = octree_keys(pos, width)
    assert root == 1.0
    order = np.argsort(keys)
    starts, wide = merged(keys[order], width[order], mass[order], root, n)
    assert n / 9 < len(starts) <= n and starts[0] == 0 and (np.diff(starts) > 0).all()
    group = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(pos)]))
    corner = pos.min(axis=0) - width[np.argmin(pos, axis=0)] / 2
    block = np.floor((pos[order] - corner) / wide[group][:, None] + 1e-9)
    np.testing.assert_array_equal(block, block[starts][group])  # all in the same block of that width
    np.testing.assert_allclose(np.bincount(group, width[order] ** 3), wide**3)  # and they fill it
    total = np.bincount(group, mass[order])
    several = np.bincount(group) > 1
    # one threshold: the merged blocks are lighter, and the block around each cell drawn is not
    around = np.floor((pos[order][starts] - corner) / (2 * wide[:, None]) + 1e-9)
    heavy = [mass[(np.floor((pos - corner) / (2 * w) + 1e-9) == b).all(axis=1)].sum() for w, b in zip(wide, around)]
    assert several.any() and total[several].max() <= min(heavy) * (1 + 1e-9)

    p = preview(cells_dump(*fine), cells_dump(*fine)["gas"], n, "x_")
    assert p["whole"] and p["nalive"] == len(pos) and len(p["pos"]) == len(p["size"]) == len(starts)
    assert p["weight"].sum(dtype=float) == pytest.approx(mass.sum(), rel=1e-5)
    centre = (mass[:, None] * pos).sum(axis=0) / mass.sum()
    np.testing.assert_allclose((p["weight"][:, None] * p["pos"]).sum(axis=0) / mass.sum(), centre, rtol=1e-4)
    np.testing.assert_allclose(p["values"], p["pos"][:, 0], atol=1e-5)  # averaged by mass, as the centres


def test_small_or_odd_grids_have_previews(fine):
    from plouf.data.previews.amr import preview

    d = cells_dump(*fine)
    p = preview(d, d["gas"], 10**6)
    np.testing.assert_allclose(p["pos"], fine[0], rtol=1e-6)  # few cells: all of them
    keep = fine[0][:, 0] < 5.3  # not a cube, and some empty cells
    pos, width, density = (v[keep] for v in fine)
    d = cells_dump(pos, width, np.where(pos[:, 1] > -2.6, 0.0, density))
    p = preview(d, d["gas"], 500)
    assert len(p["pos"]) <= 500 and np.isfinite(p["pos"]).all() and p["weight"].sum() == pytest.approx(d["gas"].get("mass")["mass"].sum(), rel=1e-5)


@pytest.mark.parametrize("cut", [False, True])
def test_the_instant_view_looks_like_the_render(fine, cut):
    from plouf.data.previews.amr import preview
    from plouf.render.proxy import splat_layer

    d = cells_dump(*fine)
    p = preview(d, d["gas"], 4000)
    st = camera(target=(5.4, -2.5, 0.6), slice=cut)
    st.fov = 15
    ref = (amr.slice_render if cut else amr.column_render)(*fine, st, 120, 90)
    im = splat_layer(p, st, 120, 90)
    np.testing.assert_array_equal(splat_layer(p, st, 120, 90, k=2), im)  # its cells fill the space: none left out
    dex = np.abs(np.log10(im / ref))
    assert np.median(dex) < 0.05 and np.percentile(dex, 90) < 0.2
