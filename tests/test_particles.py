# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""Particles without gas physics (dark matter, stars: kind "particles"), and dumps whose main layer is not the gas."""

import numpy as np
import pytest
from collisionless import CollisionlessReader, write_run

from plouf.data.readers import READERS, find_dumps, get_reader
from plouf.path.camera import CamState, pixel_size
from plouf.path.campath import normalize_look
from plouf.scenes import make_scene


@pytest.fixture
def run(tmp_path, monkeypatch):
    monkeypatch.setitem(READERS, "collisionless", CollisionlessReader)
    return [write_run(tmp_path / f"run_{i}.npz", time=1.0 + i) for i in range(2)]


VIEW = CamState(pos=[0, -40, 0], target=[0, 0, 0], up=[0, 0, 1], fov=20)


def test_main_layer_and_sinks_of_a_dump(run, sim):
    d = get_reader(path=run[0]).open(run[0])
    dm, stars = d["dark_matter"], d["stars"]
    assert d.main is dm and d.sinks is None  # the stars of a galaxy are not sinks to follow one by one
    assert d.in_look("gas") is dm and d.look_name(dm) == "gas"
    assert d.in_look("stars") is stars and d.look_name(stars) == "stars" and d.in_look("dust/0") is None
    assert len(get_reader(path=run[0]).read_sinks(run[0])["mass"]) == 0
    p = get_reader(path=sim.dumps[0]).open(sim.dumps[0])
    assert p.main is p["gas"] and p.sinks is p["sinks"] and p.look_name(p["gas"]) == "gas"


def test_scenes_without_gas(run):
    """The look's "gas" is the main layer, here the dark matter; the stars are another layer, each with its own masses."""
    sc = make_scene("native")
    sc.load(run[0], None, ["gas", "stars", "dust/0"])
    assert sc.main == "dark_matter" and sc.kind == "particles" and sorted(sc.scenes) == ["dark_matter", "stars"]
    assert sc.has("gas") and sc.has("stars") and not sc.has("dust/0") and len(sc.sinks["mass"]) == 0
    with np.load(run[0]) as f:
        dm, st = f["dm_m"].sum(), f["st_m"].sum()
    area = pixel_size(VIEW, 40.0, 200) ** 2
    main = sc.column(VIEW, 200, 200, layer="gas")
    np.testing.assert_array_equal(main, sc.column(VIEW, 200, 200))
    assert main.sum() * area == pytest.approx(dm, rel=0.03)
    assert sc.column(VIEW, 200, 200, layer="stars").sum() * area == pytest.approx(st, rel=0.03)
    assert sc.plane_cgs("gas") == sc.plane_cgs("stars") > 0
    assert not sc.load(run[0]) and sc.load(run[1]) and not sc.has("stars")  # asked for again when it is drawn


def test_frame_without_gas(run):
    from plouf.render.frame import FrameRenderer

    sc = make_scene("native")
    sc.load(run[0], None, ["stars"])
    look = normalize_look({})
    unit = np.log10(sc.plane_cgs("gas"))
    st = VIEW.copy()
    st.clim = (unit - 2.0, unit + 2.0)
    a = FrameRenderer(sc).render(st, 100, 100, look)
    assert a[45:55, 45:55].mean() > 60  # the dark matter
    look["layers"]["stars"] = {"show": True, "cmap": "viridis", "clim": st.clim, "opacity": 1.0, "quantity": None, "scale": "log"}
    b = FrameRenderer(sc).render(st, 100, 100, look)
    assert (a != b).any()


def test_previews_weigh_each_particle(run):
    """Particles of different masses: a point each its own weight, the whole mass kept, thinned (moving) or not."""
    from plouf.data.previews import make_preview
    from plouf.render.proxy import splat_layer

    p = make_preview("collisionless", run[0], 1000, ("stars",))
    with np.load(run[0]) as f:
        dm, st = f["dm_m"].sum(), f["st_m"].sum()
    assert len(p["pos"]) == len(p["weight"]) == 1000
    assert p["weight"].sum() == pytest.approx(dm) and p["weight"].max() / p["weight"].min() == pytest.approx(8, rel=1e-5)
    assert np.ndim(p["layers"]["stars"]["weight"]) == 0  # all equal: one number, as SPH particles'
    area = pixel_size(VIEW, 40.0, 200) ** 2
    for k, tol in ((1, 0.02), (2, 0.1)):
        for sample in (p, dict(p, size=None)):
            assert splat_layer(sample, VIEW, 200, 200, k).sum() * area == pytest.approx(dm, rel=tol)
        assert splat_layer(p["layers"]["stars"], VIEW, 200, 200, k).sum() * area == pytest.approx(st, rel=tol)
    cut = VIEW.copy()
    cut.slice = True
    ref = splat_layer(dict(p, weight=p["weight"].mean()), cut, 60, 60)
    assert 0 < splat_layer(p, cut, 60, 60).max() != ref.max()
    sc = make_scene("native")
    sc.load(run[0])
    xyz, w = sc.gas_sample(700)
    assert len(xyz) == len(w) == 700 and w.sum() == pytest.approx(dm)


def test_a_folder_of_dumps(run, sim, tmp_path):
    (tmp_path / "notes.txt").write_text("not a dump")
    assert find_dumps(str(tmp_path)) == run  # by name, the rest left out
    assert find_dumps(run[1]) == [run[1]] and find_dumps(str(tmp_path / "missing")) == [str(tmp_path / "missing")]
    assert find_dumps(str(sim.dir)) == sim.dumps
    empty = tmp_path / "empty"
    empty.mkdir()
    assert find_dumps(str(empty)) == []
