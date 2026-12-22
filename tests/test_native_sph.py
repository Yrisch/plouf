# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""The native SPH renderer (scenes/native/sph.py, kernels/sph.py), for when shamrock is not installed."""

import math
import multiprocessing as mp
import os
import sys

import numpy as np
import pytest
from conftest import NGAS, sink_pos

from plouf.constants import LOG_MSUN_PC2

from plouf.path.camera import CamState, pixel_size, project
from plouf.kernels.sph import SUPPORT, kernel_column
from plouf.scenes.native import sph
from plouf.scenes.native.base import density_weighted

CAM = CamState(pos=[0, -20, 0], target=[0, 0, 0], up=[0, 0, 1], fov=20)


def pixel_rays(state, nx, ny):
    """Unit direction of the ray through each pixel centre, (ny, nx, 3)."""
    d, r, u = state.basis()
    th = math.tan(math.radians(state.fov) / 2)
    ys, xs = np.mgrid[0:ny, 0:nx] + 0.5
    X = (2 * xs / nx - 1 + state.shift) * th * nx / ny
    Y = (1 - 2 * ys / ny) * th
    ray = d + X[..., None] * r + Y[..., None] * u
    return ray / np.linalg.norm(ray, axis=-1, keepdims=True)


def ray_distance(p, ray):
    """Distance from points p (n, 3) relative to the camera to the lines along the unit rays (..., 3), (n, ...)."""
    return np.linalg.norm(np.cross(p[:, None, :], ray.reshape(-1, 3)[None]), axis=-1).reshape((len(p),) + ray.shape[:-1])


def exact_column(pos, h, state, nx, ny):
    """Every particle's kernel integrated along every pixel's ray (no normalisation, no levels)."""
    rays = pixel_rays(state, nx, ny)
    rel = np.asarray(pos, float) - state.pos
    out = np.zeros((ny, nx))
    for i in range(len(rel)):
        out += kernel_column(ray_distance(rel[i : i + 1], rays)[0] / h[i]) / h[i] ** 2
    return out


def test_column_kernel_integrates_to_one():
    q = np.linspace(0, SUPPORT, 4001)
    F = kernel_column(q)
    assert np.trapezoid(F * 2 * np.pi * q, q) == pytest.approx(1.0, abs=1e-4)
    assert F[-1] == 0 and np.all(np.diff(F) <= 1e-12)  # decreasing to zero at the support
    # through the centre: twice the integral of the M4 kernel along a radius, 3 / (2 pi) h^-2
    assert kernel_column(0.0) == pytest.approx(3 / (2 * np.pi), rel=1e-3)


@pytest.mark.parametrize("h", [1e-4, 0.005, 0.05, 0.3, 1.0])
def test_a_particle_deposits_its_mass_at_any_size(h):
    """From far below a pixel to several coarse levels: the image holds the particle's mass."""
    img = sph.column_render(np.array([[0.13, 0.0, 0.07]]), np.array([h]), 2.5, CAM, 320, 180)
    # exact for the small (normalised) ones; large ones are point sampled (and spline upsampled on coarse levels)
    assert img.sum() * pixel_size(CAM, 20.0, 180) ** 2 == pytest.approx(2.5, rel=1e-3 if h < 0.1 else 5e-3)


@pytest.mark.parametrize("h", [0.2, 2.0, 5.0, 20.0])
def test_large_particles_match_the_exact_kernel(h):
    """Kernels drawn on the coarse levels (or the whole coarsest one) and upsampled."""
    p = np.array([[0.3, 0.0, 0.2]])
    img = sph.column_render(p, np.array([h]), 1.0, CAM, 320, 180)
    ref = exact_column(p, [h], CAM, 320, 180)
    assert np.abs(img - ref).max() < 0.01 * ref.max()


def test_resolved_particles_match_the_exact_kernel():
    rng = np.random.default_rng(1)
    pos = rng.normal(scale=1.0, size=(1500, 3))
    h = 0.1 * np.exp(rng.normal(scale=1.0, size=1500))
    sx, sy, z = project(CAM, pos, 320, 180)
    keep = h / pixel_size(CAM, z, 180) >= 2  # point sampling is only exact for resolved kernels
    pos, h = pos[keep], h[keep]
    img = sph.column_render(pos, h, 1.0, CAM, 320, 180)
    ref = exact_column(pos, h, CAM, 320, 180)
    assert np.abs(img - ref).max() < 0.01 * ref.max()


def test_lens_shift_translates_the_image():
    """A stereo eye (CamState.shift, whole pixels) sees the gas moved as project() moves points."""
    rng = np.random.default_rng(2)
    pos = rng.normal(scale=1.0, size=(3000, 3))
    h = np.full(3000, 0.08)
    a = sph.column_render(pos, h, 1.0, CAM, 160, 90)
    st = CAM.copy()
    st.shift = 2 * 6 / 160  # 6 px: what was at column j + 6 is now at column j
    b = sph.column_render(pos, h, 1.0, st, 160, 90)
    np.testing.assert_allclose(b[:, :-6], a[:, 6:], rtol=1e-9, atol=1e-12 * a.max())


@pytest.mark.parametrize("fov", [20, 70])
def test_column_to_points_matches_brute_force(fov):
    rng = np.random.default_rng(3)
    pos = rng.normal(scale=1.0, size=(20000, 3))
    h = 0.05 * np.exp(rng.normal(scale=0.8, size=20000))
    st = CamState(pos=[0, -4, 0], target=[0, 0, 0], up=[0, 0, 1], fov=fov)
    pts = rng.normal(scale=0.7, size=(40, 3))
    got = sph.column_to_points(pos, h, 1.0, st, pts)
    d = st.basis()[0]
    rel = pos - st.pos
    z = rel @ d
    ref = []
    for p in pts:
        ray = (p - st.pos) / np.linalg.norm(p - st.pos)
        b = np.linalg.norm(np.cross(rel, ray), axis=1)
        ok = (z > 1e-3) & (z < (p - st.pos) @ d)
        ref.append(np.sum(kernel_column(b[ok] / h[ok]) / h[ok] ** 2))
    np.testing.assert_allclose(got, ref, rtol=1e-3)  # the renderer's kernel table vs np.interp
    assert got.max() > 0


def test_wide_angle_columns_are_exact_off_axis():
    """Off the view axis the footprint is stretched radially: rays, not the image plane, decide."""
    rng = np.random.default_rng(5)
    st = CamState(pos=[0, -3, 0], target=[0, 0, 0], up=[0, 0, 1], fov=90)
    pos = rng.uniform(-2.5, 2.5, size=(400, 3)) * [1, 0.3, 1]
    h = rng.uniform(0.05, 0.4, size=400)
    sx, sy, z = project(st, pos, 160, 90)
    keep = h / pixel_size(st, z, 90) >= 2  # resolved (point sampling is exact for those)
    img = sph.column_render(pos[keep], h[keep], 1.0, st, 160, 90)
    ref = exact_column(pos[keep], h[keep], st, 160, 90)
    assert np.abs(img - ref).max() < 0.01 * ref.max()
    np.testing.assert_allclose(img.sum(), ref.sum(), rtol=3e-3)


# ---------------------------------------------------------------------- scene on the synthetic dumps


@pytest.fixture
def scene(sim):
    sc = sph.NativeSPHScene()
    assert sc.load(sim.dumps[1]) and not sc.load(sim.dumps[1])  # loaded once
    return sc


def test_scene_reads_the_dump(scene, sim):
    assert scene.loaded and scene.npart == NGAS - 150
    assert scene.time_myr == pytest.approx(0.1)  # code units are pc, Msun, Myr
    assert scene.pc_per_unit == pytest.approx(1.0) and scene.sigma_unit == pytest.approx(1.0)
    sk = scene.sinks
    assert list(sk["id"]) == [0, 1, 2]  # sink 3 forms at dump 2
    np.testing.assert_allclose(sk["pos"][0], sink_pos(0, 1), atol=1e-12)
    assert sk["mass"][2] == pytest.approx(50.0)
    xyz, w = scene.gas_sample(500)
    assert xyz.shape == (500, 3) and w * 500 == pytest.approx(scene.npart * 1e-3)


def test_scene_column_holds_the_gas_mass(scene):
    """Seen from far, the whole ball is in the frame: the image holds the living gas mass [Msun]."""
    st = CamState(pos=[0, -60, 0], target=[0, 0, 0], up=[0, 0, 1], fov=12)
    sig = scene.column(st, 200, 200)  # Msun / pc^2
    assert sig.sum() * pixel_size(st, 60.0, 200) ** 2 == pytest.approx(scene.npart * 1e-3, rel=0.02)


def test_frame_renderer_with_the_native_scene(scene):
    from plouf.path.campath import DEFAULT_LOOK
    from plouf.render.frame import FrameRenderer

    st = CamState(pos=[0, -4, 1], target=[0, 0, 0], up=[0, 0, 1], extinction=1.0)
    tm = {}
    img = FrameRenderer(scene).render(st, 96, 54, dict(DEFAULT_LOOK, sinks="stars"), tm)
    assert img.shape == (54, 96, 3) and img.dtype == np.uint8 and img.max() > 0
    assert "stars" in tm  # stars with extinction through the gas


def test_make_scene(monkeypatch, sim):
    from plouf import scenes
    from plouf.scenes import shamrock

    sc = scenes.make_scene("native")
    assert sc.name == "native" and sc.path is None and not sc.loaded
    assert sc.load(sim.dumps[1]) and not sc.load(sim.dumps[1])
    assert isinstance(sc.main_scene, sph.NativeSPHScene) and sc.kind == "sph" and sc.main == "gas"
    assert sc.npart == NGAS - 150 and sc.meta()["layers"] == {"gas": {"engine": "native", "kind": "sph"}}

    def no_shamrock(cfg="0:0", loglevel=0):
        raise ImportError("No module named 'shamrock'")

    monkeypatch.setattr(shamrock, "init_shamrock", no_shamrock)
    assert scenes.make_scene("auto").name == "native"  # the fallback
    with pytest.raises(ImportError):
        scenes.make_scene("shamrock")
    with pytest.raises(ValueError):
        scenes.make_scene("povray")
    for engine, kind in scenes.SCENES:  # the registry names real classes
        assert scenes.scene_class(engine, kind).kind == kind


def test_render_process_without_shamrock(sim):
    """The editor's render process with the native engine: spawned from the package, answers a render."""
    from plouf.path.campath import DEFAULT_LOOK
    from plouf.render.server import server_main

    ctx = mp.get_context("spawn")
    conn, child = ctx.Pipe()
    proc = ctx.Process(target=server_main, args=(child, "0:0", 500, "native"), daemon=True)
    proc.start()
    try:
        st = CamState(pos=[0, -4, 1], target=[0, 0, 0], up=[0, 0, 1])
        conn.send({"cmd": "render", "id": 1, "dump": sim.dumps[0], "state": st.to_dict(), "nx": 64, "ny": 36,
                   "look": dict(DEFAULT_LOOK), "format": "phantom"})  # fmt: skip
        got = {}
        while "frame" not in got and "error" not in got:
            assert conn.poll(60), "no answer from the render process"
            m = conn.recv()
            got[m["type"]] = m
        assert "error" not in got, got.get("error", {}).get("msg")
        assert got["engine"]["name"] == "native"
        assert got["loaded"]["sample"].shape == (500, 3)
        assert got["frame"]["rgb"].shape == (36, 64, 3) and got["frame"]["info"]["engine"] == "native"
        conn.send({"cmd": "quit"})
        proc.join(30)
    finally:
        if proc.is_alive():
            proc.terminate()


def test_movie_render_without_shamrock(sim, tmp_path, monkeypatch):
    from plouf import render_movie
    from plouf.path.campath import CameraPath, Keyframe

    p = CameraPath(keyframes=[Keyframe(0, CamState(pos=[0, -4, 1], target=[0, 0, 0], up=[0, 0, 1], dump=0)),
                              Keyframe(1, CamState(pos=[1, -4, 1], target=[0, 0, 0], up=[0, 0, 1], dump=4))],
                   duration=1, fps=3, resolution=(64, 36), dumps=sim.dumps)  # fmt: skip
    f = tmp_path / "p.json"
    p.save(f)
    out = tmp_path / "frames"
    monkeypatch.setattr(sys, "argv", ["plouf render", str(f), "--out", str(out), "--engine", "native"])
    render_movie.main()
    assert sorted(os.listdir(out)) == [f"frame_{i:05d}.png" for i in range(p.n_frames)]


def test_huge_particle_and_camera_inside_the_gas():
    """Close-ups: kernels much wider than the frame, particles around the camera; finite, non-negative."""
    rng = np.random.default_rng(4)
    pos = rng.normal(scale=0.3, size=(5000, 3))
    h = np.full(5000, 0.2)
    st = CamState(pos=[0, -0.05, 0], target=[0, 0, 0], up=[0, 0, 1], fov=70)
    img = sph.column_render(pos, h, 1.0, st, 128, 72)
    assert np.all(np.isfinite(img)) and img.min() >= 0 and img.max() > 0
    assert math.isfinite(img.sum())


def test_render_process_drops_stale_renders_but_not_exports(sim, tmp_path):
    from PIL import Image

    from plouf.path.campath import DEFAULT_LOOK
    from plouf.render.server import server_main

    ctx = mp.get_context("spawn")
    conn, child = ctx.Pipe()
    gen = ctx.Value("i", 1)  # the view changed since generation 0
    proc = ctx.Process(target=server_main, args=(child, "0:0", 500, "native", gen), daemon=True)
    proc.start()
    try:
        st = CamState(pos=[0, -4, 1], target=[0, 0, 0], up=[0, 0, 1]).to_dict()
        base = {"cmd": "render", "dump": sim.dumps[0], "state": st, "nx": 32, "ny": 18, "look": dict(DEFAULT_LOOK)}
        conn.send({**base, "id": 1, "gen": 0})
        conn.send({**base, "id": 2, "gen": 0, "save": str(tmp_path / "f.png")})  # an export: always finished
        got = {}
        while not {1, 2} <= got.keys():
            assert conn.poll(60), "no answer from the render process"
            m = conn.recv()
            if "id" in m and m["type"] in ("frame", "saved", "cancelled", "error"):
                got[m["id"]] = m
        assert got[1]["type"] == "cancelled"
        assert got[2]["type"] == "saved" and got[2]["file"] == str(tmp_path / "f.png")  # written by the render process
        assert Image.open(tmp_path / "f.png").size == (32, 18)
        # a scientific figure: larger than its picture; one that fails is reported, and the process goes on
        ortho = {**st, "ortho": True}
        conn.send({**base, "state": ortho, "id": 4, "save": str(tmp_path / "fig.png"), "figure": {"title": "T"}})
        while (m := conn.recv()).get("id") != 4:
            pass
        assert m["type"] == "saved" and Image.open(tmp_path / "fig.png").size > (32, 18)
        conn.send({**base, "state": ortho, "id": 5, "save": str(tmp_path / "no" / "fig.pdf"), "figure": {}})
        while (m := conn.recv()).get("id") != 5:
            pass
        assert m["type"] == "error"
        conn.send({**base, "id": 3, "gen": 1})  # a preview: the same picture without the overlays (drawn by the editor)
        while (m := conn.recv()).get("id") != 3:
            pass
        img = np.array(Image.open(tmp_path / "f.png"))
        differ = (img != m["rgb"]).any(axis=2)
        assert m["type"] == "frame" and differ[9:, 16:].any() and not differ[:9].any()  # the time label, bottom right
        conn.send({"cmd": "quit"})
        proc.join(30)
    finally:
        if proc.is_alive():
            proc.terminate()


def test_the_native_renderer_checks_for_cancellation_while_rendering():
    from plouf.scenes import Cancelled

    rng = np.random.default_rng(6)
    pos = rng.normal(size=(200_000, 3))
    h = 0.05 * np.exp(rng.normal(scale=0.7, size=200_000))
    calls = []

    def check():
        calls.append(1)
        if len(calls) == 3:
            raise Cancelled

    with pytest.raises(Cancelled):
        sph.column_render(pos, h, 1.0, CAM, 640, 360, check=check)
    assert len(calls) == 3  # stopped at the third check, mid-frame


# ---------------------------------------------------------------------- layers


@pytest.fixture
def dusty(tmp_path):
    from phantom import write_dusty

    return write_dusty(str(tmp_path / "dusty"))


def test_scenes_of_several_layers(dusty, monkeypatch):
    """Each layer drawn gets its own scene; an engine that only renders the gas leaves the others to the native one."""
    from plouf import scenes

    sc = scenes.make_scene("native")
    assert sc.load(dusty, None, ["dust/0", "nothing"])  # a layer the dump does not have: left out
    assert set(sc.scenes) == {"gas", "dust/0"} and sc.has("dust/0") and not sc.has("nothing")
    assert sc.scenes["dust/0"].npart == 2000 and sc.scenes["dust/0"].particle_mass == pytest.approx(1e-4)
    st = CamState(pos=[0.75, -8, 0], target=[0.75, 0, 0], up=[0, 0, 1], fov=12)  # the balls at x = 18 and 46 px
    gas, dust = sc.column(st, 64, 32), sc.column(st, 64, 32, layer="dust/0")
    assert gas[:, :24].sum() > 10 * gas[:, 40:].sum() and dust[:, 40:].sum() > 10 * dust[:, :24].sum()  # side by side
    assert dust.sum() == pytest.approx(gas.sum() / 10, rel=0.05)  # 10x lighter particles

    class GasOnly(sph.NativeSPHScene):
        name, main_only = "gasonly", True

    monkeypatch.setitem(scenes.SCENES, ("gasonly", "sph"), ("native.sph", "NativeSPHScene"))
    monkeypatch.setattr(scenes, "scene_class", lambda engine, kind: GasOnly if engine == "gasonly" else sph.NativeSPHScene)
    sc = scenes.LayerScenes("gasonly")
    sc.load(dusty, None, ["dust/0"])
    assert sc.meta()["layers"] == {"gas": {"engine": "gasonly", "kind": "sph"}, "dust/0": {"engine": "native", "kind": "sph"}}


def test_frames_blend_the_layers(dusty):
    from plouf import scenes
    from plouf.path.campath import new_look
    from plouf.render.frame import FrameRenderer

    sc = scenes.make_scene("native")
    fr = FrameRenderer(sc)
    st = CamState(pos=[0.75, -8, 0], target=[0.75, 0, 0], up=[0, 0, 1], fov=12, clim=(-1 + LOG_MSUN_PC2, 2 + LOG_MSUN_PC2))  # cgs
    look = new_look()
    look.update(time_label=False, show_cores=False)
    sc.load(dusty, None, [])
    gas_only = fr.render(st, 64, 32, look)
    look["layers"]["dust/0"] = {"cmap": "viridis"}
    sc.load(dusty, None, ["dust/0"])
    both = fr.render(st, 64, 32, look)
    np.testing.assert_array_equal(both[:, :12], gas_only[:, :12])  # no dust there: the gas as it was
    assert (both[:, 40:] != gas_only[:, 40:]).sum() > 100  # the dust over the gas
    look["layers"]["dust/0"]["opacity"] = 0.0
    np.testing.assert_array_equal(fr.render(st, 64, 32, look), gas_only)
    look["layers"]["gas"]["show"] = False  # the dust alone, opaque
    look["layers"]["dust/0"]["opacity"] = 1.0
    alone = fr.render(st, 64, 32, look)
    assert alone[:, :12].max() < gas_only[:, :12].max()  # no gas there any more


def test_render_process_draws_the_layers_of_the_look(dusty):
    """A layer ticked after the dump is loaded: the render process loads it and draws it over the gas."""
    from plouf.path.campath import new_look
    from plouf.render.server import server_main

    ctx = mp.get_context("spawn")
    conn, child = ctx.Pipe()
    proc = ctx.Process(target=server_main, args=(child, "0:0", 500, "native"), daemon=True)
    proc.start()
    try:
        st = CamState(pos=[0.75, -8, 0], target=[0.75, 0, 0], up=[0, 0, 1], fov=12, clim=(-1 + LOG_MSUN_PC2, 2 + LOG_MSUN_PC2))  # cgs
        look = new_look()
        look.update(time_label=False, show_cores=False)
        frames = []
        for i, layers in enumerate(({}, {"dust/0": {"cmap": "viridis"}})):
            look["layers"].update(layers)
            conn.send({"cmd": "render", "id": i, "dump": dusty, "state": st.to_dict(), "nx": 64, "ny": 32, "look": look})
            while True:
                assert conn.poll(60), "no answer from the render process"
                m = conn.recv()
                assert m["type"] != "error", m["msg"]
                if m["type"] == "frame":
                    frames.append(m)
                    break
        gas, both = frames[0]["rgb"], frames[1]["rgb"]
        np.testing.assert_array_equal(both[:, :12], gas[:, :12])
        assert (both[:, 40:] != gas[:, 40:]).sum() > 100  # the dust, loaded for the second request
        conn.send({"cmd": "quit"})
        proc.join(30)
    finally:
        if proc.is_alive():
            proc.terminate()


def test_density_weighted_quantity_matches_brute_force():
    """A quantity averaged along the rays: sum m A F / sum m F over the exact kernel integrals (splash's and sarracen's dens_weight)."""
    rng = np.random.default_rng(5)
    pos = rng.normal(scale=1.0, size=(800, 3))
    h = 0.3 * np.exp(rng.normal(scale=0.3, size=800))
    m = rng.uniform(0.5, 2.0, 800)
    A = pos[:, 0] * 3.0 - 1.0  # signed: a velocity-like field
    den, num = sph.column_render(pos, h, m, CAM, 160, 90, values=A)
    rays = pixel_rays(CAM, 160, 90)
    F = np.stack([kernel_column(ray_distance((pos - CAM.pos)[i : i + 1], rays)[0] / h[i]) / h[i] ** 2 for i in range(len(pos))])
    ref_den, ref_num = np.tensordot(m, F, 1), np.tensordot(m * A, F, 1)
    seen = ref_den > 0.05 * ref_den.max()
    got = density_weighted(num, den)
    ref = ref_num / np.where(ref_den > 0, ref_den, 1)
    assert np.abs(got - ref)[seen].max() < 0.02 * np.abs(A).max()
    assert np.all(np.isnan(got[den == 0]))  # nothing to average: NaN (drawn at the bottom of the colormap)
    d2, n2 = sph.column_render(pos, h, m, CAM, 160, 90, values=np.full(800, 7.0))
    r7 = density_weighted(n2, d2)
    assert np.isfinite(r7[d2 > 1e-6 * d2.max()]).all()
    np.testing.assert_allclose(r7[np.isfinite(r7)], 7.0, rtol=1e-5)  # a constant stays, even where faint (float32 stamp tables)
    big = rng.normal(scale=1.0, size=(50, 3)), np.full(50, 4.0)  # kernels on the coarse levels only: their maps upsampled
    d3, n3 = sph.column_render(big[0], big[1], 1.0, CAM, 160, 90, values=np.where(big[0][:, 0] > 0, 5.0, -5.0))
    r = density_weighted(n3, d3)
    assert np.nanmin(r) >= -5 - 1e-9 and np.nanmax(r) <= 5 + 1e-9  # never out of the values' range (ringing near empty pixels)


def test_scene_draws_the_density(scene, sim):
    """The standard quantity density, rho = m (hfact / h)^3, averaged along the rays, in g/cm^3."""
    from plouf.constants import MSUN_G, PC_CM
    from plouf.data.quantities import display, plane_cgs, quantities, read_quantity
    from plouf.data.readers import get_reader

    d = get_reader(None, sim.dumps[1]).open(sim.dumps[1])
    gas = d["gas"]
    assert quantities(gas)[0] == "density" and "x" not in quantities(gas)
    assert display(gas, "density", None, d.units)[0] == "g/cm³" and plane_cgs(gas, "density", d.units) == pytest.approx(MSUN_G / PC_CM**3)
    q = gas.get("size", "alive")
    rho = read_quantity(gas, "density")[q["alive"]]  # as stored: code units
    np.testing.assert_allclose(rho, 1e-3 * (1.2 / q["size"][q["alive"]].astype(float)) ** 3, rtol=1e-6)
    st = CamState(pos=[0, -30, 0], target=[0, 0, 0], up=[0, 0, 1], fov=20)
    img = scene.column(st, 64, 64, quantity="density")
    seen = np.isfinite(img)
    assert seen[32, 32] and not seen[0, 0]  # the ball, nothing in the corners
    assert rho.min() * (1 - 1e-5) <= np.nanmin(img) and np.nanmax(img) <= rho.max() * (1 + 1e-5)  # an average of them


def test_frames_draw_a_layer_quantity(tmp_path, monkeypatch):
    """A frame of the gas drawn as its temperature (hot at x > 0); an engine that draws only columns leaves it to a native scene."""
    from phantom import write_warm

    import plouf.scenes as scenes
    from plouf.path.campath import DEFAULT_LOOK
    from plouf.render.frame import FrameRenderer

    path = write_warm(str(tmp_path / "w"))
    st = CamState(pos=[0, -12, 0], target=[0, 0, 0], up=[0, 0, 1], fov=20, clim=(0.5, 3.5))
    look = dict(DEFAULT_LOOK, layers={"gas": {"quantity": "temperature", "cmap": "gray"}}, show_stars=False, time_label=False)

    class ColumnsOnly(sph.NativeSPHScene):  # like shamrock: columns only
        name = "columns"
        quantities = False

        def column(self, state, nx, ny, check=None):
            return super().column(state, nx, ny, check)

    monkeypatch.setattr(sph, "ColumnsOnly", ColumnsOnly, raising=False)
    monkeypatch.setitem(scenes.SCENES, ("columns", "sph"), ("native.sph", "ColumnsOnly"))
    for engine in ("native", "columns"):
        sc = scenes.LayerScenes(engine)
        sc.load(path)
        img = FrameRenderer(sc).render(st, 96, 64, look).astype(float).mean(axis=2)
        assert img[32, 60] > 200 and img[32, 36] < 0.4 * 255  # 1000 K (log 3: near white) right, 10 K (log 1) left
        assert img[2, 2] == 0  # nothing seen: the bottom of the colormap
        assert ("quantities", "gas") in sc.scenes if engine == "columns" else True
        np.testing.assert_allclose(sc.column(st, 96, 64, quantity="vx")[32, 48], 0.0, atol=0.05)  # km/s, signed: averages to 0 at x = 0


@pytest.mark.parametrize("shift", [0.0, 0.1])
def test_slice_matches_the_sph_interpolation_on_the_plane(shift):
    """Each pixel: sum m W(|P - x| / h) / h^3 at the point P where its ray meets the plane through the target facing the camera."""
    rng = np.random.default_rng(8)
    pos = rng.normal(scale=1.0, size=(600, 3))
    h = 0.3 * np.exp(rng.normal(scale=0.3, size=600))
    m = rng.uniform(0.5, 2.0, 600)
    st = CamState(pos=[0.3, -20, 1.0], target=[0.1, 0.2, -0.1], up=[0, 0, 1], fov=20, slice=True, shift=shift)
    img = sph.slice_render(pos, h, m, st, 80, 60)
    rays = pixel_rays(st, 80, 60)
    d = st.basis()[0]
    D = (st.target - st.pos) @ d
    P = st.pos + rays * (D / (rays @ d))[..., None]
    q = np.linalg.norm(P[None] - pos[:, None, None], axis=-1) / h[:, None, None]
    W = np.where(q < 1, 1 - 1.5 * q**2 + 0.75 * q**3, np.where(q < 2, 0.25 * (2 - q) ** 3, 0)) / np.pi / h[:, None, None] ** 3
    np.testing.assert_allclose(img, np.tensordot(m, W, 1), rtol=1e-9, atol=1e-12)
    den, num = sph.slice_render(pos, h, m, st, 80, 60, values=pos[:, 2])
    np.testing.assert_array_equal(den, img)
    np.testing.assert_allclose(num, np.tensordot(m * pos[:, 2], W, 1), rtol=1e-9, atol=1e-12)
    np.testing.assert_array_equal(img, sph.slice_render(pos, h, m, st, 80, 60, parallel=False))  # the instant views' serial pass


def test_scene_slices_and_their_sinks(scene, sim, monkeypatch):
    """A slice camera: the density on the plane (code units); the frame shows only the sinks near it; an engine of columns only leaves it to native."""
    import plouf.scenes as scenes
    from plouf.constants import MSUN_G, PC_CM
    from plouf.path.campath import DEFAULT_LOOK
    from plouf.render.compose import sinks_in_slice
    from plouf.render.frame import FrameRenderer

    st = CamState(pos=[0, -30, 0], target=[0, 0, 0], up=[0, 0, 1], fov=20, slice=True)
    rho = scene.column(st, 64, 64)
    g = scene.elements
    ref = sph.slice_render(g["pos"], g["h"], g["mass"], st, 64, 64)
    assert scene.plane_cgs(slice=True) == pytest.approx(MSUN_G / PC_CM**3)
    np.testing.assert_allclose(rho, ref, rtol=1e-12)
    assert rho[32, 32] > 0 and rho[0, 0] == 0
    look = dict(DEFAULT_LOOK, sinks="markers", slice_sinks=0.02)
    fr = FrameRenderer(scene)
    every = fr.sinks_at(1, look)
    near = sinks_in_slice(every, st, look, 64)
    y = every["core_pos"][:, 1]
    assert 0 < len(near["core_pos"]) == int((np.abs(y) <= 0.02 * 2 * 30 * math.tan(math.radians(10))).sum()) < len(y)
    st.slice = False
    assert sinks_in_slice(every, st, look, 64) is every

    class ColumnsOnly(sph.NativeSPHScene):
        name = "columns"
        slices = False

    monkeypatch.setattr(sph, "ColumnsOnly", ColumnsOnly, raising=False)
    monkeypatch.setitem(scenes.SCENES, ("columns", "sph"), ("native.sph", "ColumnsOnly"))
    ls = scenes.LayerScenes("columns")
    ls.load(sim.dumps[1])
    st.slice = True
    np.testing.assert_allclose(ls.column(st, 64, 64), rho, rtol=1e-12)
    assert ("quantities", "gas") in ls.scenes
