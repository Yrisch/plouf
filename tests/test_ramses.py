# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""The RAMSES reader (data/readers/ramses.py), on synthetic outputs (tests/ramses.py)."""

import math
import os

import numpy as np
import pytest
from ramses import UNITS, leaves, octree, write_output

from plouf.constants import KM_CM, PC_CM
from plouf.data.quantities import dims_of, quantities
from plouf.data.readers import detect, find_dumps, get_reader
from plouf.path.camera import CamState, pixel_size


def ball(cells, level):
    return np.linalg.norm(cells - [0.4, 0.5, 0.6], axis=-1) < 0.5**level * 1.5


def flow(x, level):
    """density, velocity, pressure and a scalar: a different one everywhere."""
    return [1 + x[:, 0] + 10 * x[:, 1] ** 2 + level, x[:, 1], -x[:, 2], x[:, 0] * x[:, 1], 2 + x[:, 2], 0.01 * x[:, 0]]


@pytest.fixture(scope="module")
def tree():
    return octree(ball, 3, 6)


def cells(n=5, seed=0, stars=0):
    """Columns of n particles as older versions write them, the last ones stars; ids from 1."""
    rng = np.random.default_rng(seed)
    born = np.where(np.arange(n) >= n - stars, -0.5, 0.0)
    return [*rng.random((3, n)), *rng.normal(size=(3, n)), rng.choice([1.0, 8.0], n), np.arange(1, n + 1, dtype="<i4"),
            rng.integers(3, 7, n).astype("<i4"), born, np.where(born != 0, 0.02, 0.0)]  # fmt: skip


@pytest.mark.parametrize("ncpu, boundary, boxlen", [(1, False, 1.0), (3, False, 80.0), (4, True, 2.0)])
def test_the_gas_is_the_leaf_cells(tmp_path, tree, ncpu, boundary, boxlen):
    d = write_output(tmp_path, tree=tree, hydro=flow, ncpu=ncpu, boundary=boundary, boxlen=boxlen)
    dump = get_reader("ramses").open(d)
    gas = dump["gas"]
    pos, level = leaves(tree)
    assert gas.kind == "amr" and gas.n == len(pos) and len(np.unique(level)) == 4
    q = gas.get(*gas.provides)
    assert set(q) == {"pos", "size", "alive", "mass", "density", "vel"} and q["alive"].all()
    order, ref = np.lexsort(q["pos"].T), np.lexsort(pos.T)
    np.testing.assert_allclose(q["pos"][order], pos[ref] * boxlen, rtol=1e-14)
    np.testing.assert_allclose(q["size"][order], boxlen * 0.5 ** level[ref], rtol=1e-14)
    assert np.sum(q["size"] ** 3) == pytest.approx(boxlen**3)  # the box, once
    x, lev = q["pos"] / boxlen, np.round(np.log2(boxlen / q["size"]))
    ref = flow(x, lev)  # each cell its own values
    np.testing.assert_allclose(q["density"], ref[0])
    np.testing.assert_allclose(q["mass"], ref[0] * q["size"] ** 3)
    np.testing.assert_allclose(q["vel"], np.stack(ref[1:4], axis=1), atol=1e-14)
    assert list(gas.fields) == ["density", "velocity_x", "velocity_y", "velocity_z", "pressure", "scalar_1"]
    np.testing.assert_allclose(gas.read("pressure")["pressure"], ref[4])
    at = np.array([7, 0, gas.n - 1])
    np.testing.assert_array_equal(gas.read("scalar_1", at=at)["scalar_1"], gas.read("scalar_1")["scalar_1"][at])
    np.testing.assert_array_equal(gas.get("mass", "vel", at=at)["mass"], q["mass"][at])
    assert quantities(gas) == list(gas.fields) and dims_of(gas, "pressure") == (-1, 1, -2)
    u = dump.units
    assert (u["udist"], u["utime"]) == (UNITS["unit_l"], UNITS["unit_t"]) and u["umass"] == pytest.approx(UNITS["unit_d"] * UNITS["unit_l"] ** 3)
    assert dump.time == dump.clock == 0.5 and dump.sinks is None


def test_what_the_variables_are(tmp_path, tree):
    names = lambda d: list(get_reader("ramses").open(d)["gas"].fields)  # noqa: E731

    def mhd(x, level):  # the field on the faces: the same number on the face two cells share
        h = 0.5 ** (level + 1)
        face = lambda k, side: np.sin(40 * (x[:, k] + side * h))  # noqa: E731
        return [*flow(x, level)[:4], *(face(k, -1) for k in range(3)), *(face(k, 1) for k in range(3)), 1 + x[:, 0], x[:, 1]]

    b = [f"B_{x}_{s}" for s in ("left", "right") for x in "xyz"]
    v = [f"velocity_{x}" for x in "xyz"]
    assert names(write_output(tmp_path, 1, tree, mhd)) == ["density", *v, *b, "pressure", "scalar_1"]
    scalars = lambda x, level: [*flow(x, level), *(np.cos(k * x[:, 0]) for k in range(6))]  # noqa: E731
    assert names(write_output(tmp_path, 2, tree, scalars)) == ["density", *v, "pressure", *(f"scalar_{k}" for k in range(1, 8))]  # as many variables
    metals = write_output(tmp_path, 3, tree, flow, particles=cells())
    assert names(metals)[5] == "metallicity"  # the particles have theirs
    new = ["# version:  1", "# ivar, variable_name, variable_type", "  1, density, d", "  2, velocity_x, d", "  3, velocity_y, d",
           "  4, velocity_z, d", "  5, pressure, d", "  6, dust_ratio, d"]  # fmt: skip
    old = ["nvar        =  6", *(f"variable #{i}: {n}" for i, n in enumerate(["density", *v, "thermal_pressure", "HII"], 1))]
    assert names(write_output(tmp_path, 4, tree, flow, hydro_names=new))[4:] == ["pressure", "dust_ratio"]
    assert names(write_output(tmp_path, 5, tree, flow, hydro_names=old))[4:] == ["thermal_pressure", "HII"]
    assert names(write_output(tmp_path, 6, tree, flow, hydro_names=new[:4]))[4:] == ["pressure", "scalar_1"]  # not of these files


def test_stars_and_dark_matter(tmp_path, tree):
    p = cells(200, stars=30)
    p[7][3] = -1  # debris, or the cloud of a sink: neither
    d = write_output(tmp_path, 1, tree, flow, p, nstar=30, boxlen=2.0)
    dump = get_reader("ramses").open(d)
    dm, st = dump["dark_matter"], dump["stars"]
    assert dm.kind == st.kind == "particles" and dm.n == st.n == 200 and list(dump.layers) == ["gas", "dark_matter", "stars"]
    a, b = dm.get(*dm.provides), st.get(*st.provides)
    assert a["alive"].sum() == 169 and b["alive"].sum() == 30 and not a["alive"][3] and not (a["alive"] & b["alive"]).any()
    np.testing.assert_array_equal(b["pos"], np.stack(p[:3], axis=1))
    np.testing.assert_array_equal(b["mass"], p[6])
    np.testing.assert_allclose(a["size"], 2.0 * 0.5 ** p[8].astype(float))
    np.testing.assert_array_equal(b["id"][170:], p[7][170:])
    assert len(np.unique(a["id"])) == 200 and (a["id"][170:] < 0).all()  # a star's id is not one of the dark matter
    np.testing.assert_array_equal(st.get("id", "alive", at=[180, 2])["alive"], [True, False])
    assert dims_of(st, "birth_time") == (0, 0, 1) and "id" not in quantities(st) and "x" not in quantities(st)

    # initial conditions that give the dark matter a birth time: the metals tell, as the header counts 30 stars
    q = [c.copy() for c in p]
    q[7][3], q[9][:] = 4, -2.0
    dump = get_reader("ramses").open(write_output(tmp_path, 2, tree, None, q, nstar=30))
    assert dump["stars"].get("alive")["alive"].sum() == 30 and dump["dark_matter"].get("alive")["alive"].sum() == 170

    # recent versions: families (0 to 5 and negative: tracers), long ids, names
    fam = np.array([1, 2, 1, 3, 4, -1, 2, 1], "i1")
    n = len(fam)
    r = cells(n)
    r = [*r[:7], np.arange(n, dtype="<i8") + 2**40, r[8], fam, np.zeros(n, "i1"), r[9], r[10]]
    for k, names in enumerate((None, [f" {i}, {c}, d" for i, c in enumerate(
            ["position_x", "position_y", "position_z", "velocity_x", "velocity_y", "velocity_z", "mass", "identity", "levelp", "family", "tag",
             "birth_time", "metallicity"], 1)])):  # fmt: skip
        dump = get_reader("ramses").open(write_output(tmp_path, 3 + k, tree, flow, r, nstar=2, part_names=names))
        np.testing.assert_array_equal(dump["stars"].get("alive")["alive"], fam == 2)
        np.testing.assert_array_equal(dump["dark_matter"].get("alive")["alive"], fam == 1)
        assert dump["stars"].get("id")["id"][1] == 2**40 + 1

    only = get_reader("ramses").open(write_output(tmp_path, 9, tree, None, [c for c in cells(50)[:9]]))  # a dark matter run, no birth times
    assert list(only.layers) == ["dark_matter"] and only.main is only["dark_matter"] and only.main.get("alive")["alive"].all()


def test_cosmological_time(tmp_path, tree):
    """The time shown is the age of the universe; the velocities go with the files' own; the units are those of each output."""
    from plouf.path.track.sinks import SinkTracks

    flat = {"H0": 70.0, "omega_m": 0.3, "omega_l": 0.7, "omega_k": 0.0}
    hubble = 70.0 * KM_CM / (1e6 * PC_CM)
    dumps = []
    for i, a in enumerate((0.25, 0.5, 1.0)):
        u = {"unit_l": 1e26 * a, "unit_d": 1e-29 / a**3, "unit_t": 4e17 * a**2}
        dumps.append(write_output(tmp_path, i + 1, tree, flow, cells(9), time=-1.0 + a, units=u, info={**flat, "aexp": a}))
        dump = get_reader("ramses").open(dumps[-1])
        age = 2 / (3 * hubble * math.sqrt(0.7)) * math.asinh(math.sqrt(0.7 / 0.3) * a**1.5)
        assert dump.time * dump.units["utime"] == pytest.approx(age, rel=1e-9) and dump.clock == pytest.approx(-1.0 + a)
        assert dims_of(dump["dark_matter"], "birth_time") is None
    for _ in range(2):  # built, then from its cache
        tr = SinkTracks.build(dumps)
        assert tr.nsink == 0 and tr.ndump == 3
        np.testing.assert_allclose(tr.clock, [-0.75, -0.5, 0.0])
        assert (np.diff([tr.time[i] * tr.code_units(i)["utime"] for i in range(3)]) > 0).all()
        assert [tr.code_units(i)["udist"] for i in range(3)] == pytest.approx([2.5e25, 5e25, 1e26])
    sitter = get_reader("ramses").open(write_output(tmp_path, 4, tree, flow, info={"H0": 50.0, "aexp": 0.5}))
    assert sitter.time * sitter.units["utime"] == pytest.approx(2 / 3 * 0.5**1.5 / (50.0 * KM_CM / (1e6 * PC_CM)), rel=1e-9)


def test_finding_outputs(tmp_path, tree, sim):
    dumps = [write_output(tmp_path, i, tree, flow) for i in (1, 2, 10)]
    (tmp_path / "namelist.nml").write_text("&RUN_PARAMS\n/\n")
    (tmp_path / "output_00011").mkdir()  # not written yet
    assert detect(dumps[0]) == "ramses" and detect(sim.dumps[0]) == "phantom"
    assert find_dumps(str(tmp_path)) == dumps  # a run's folder
    assert find_dumps(dumps[1]) == [dumps[1]]
    for f in ("info_00002.txt", "amr_00002.out00001"):  # a file of an output, picked in a dialog
        assert find_dumps(os.path.join(dumps[1], f)) == [dumps[1]]
    odd = tmp_path / "with [brackets]"
    odd.mkdir()
    assert detect(write_output(odd, 1, tree, flow)) == "ramses"


def test_files_it_cannot_read(tmp_path, tree):
    d = write_output(tmp_path, 1, tree, flow)
    with open(os.path.join(d, "hydro_00001.out00002"), "ab") as f:
        f.write(b"more")
    with pytest.raises(ValueError, match="hydro_00001.out00002: not the layout plouf knows"):
        get_reader("ramses").open(d)["gas"].read("density")
    with pytest.raises(ValueError, match="2D RAMSES run"):
        get_reader("ramses").open(write_output(tmp_path, 2, tree, flow, info={"ndim": 2}))
    with pytest.raises(ValueError, match="not a RAMSES output"):
        get_reader("ramses").open(str(tmp_path))
    d = write_output(tmp_path, 3, tree, flow)
    os.remove(os.path.join(d, "amr_00003.out00003"))
    with pytest.raises(OSError):
        get_reader("ramses").open(d)["gas"].get("pos")


def test_the_particles_are_drawn(tmp_path, tree):
    """The dark matter is the main layer, the stars another one, until the cells are drawn."""
    from plouf.data.previews import make_preview
    from plouf.scenes import make_scene

    d = write_output(tmp_path, 1, tree, flow, cells(4000, stars=1000), nstar=1000)
    p = cells(4000, stars=1000)
    sc = make_scene("native")
    sc.load(d, None, ["stars"])
    assert sc.main == "dark_matter" and sc.fmt is None
    st = CamState(pos=[0.5, -9.5, 0.5], target=[0.5, 0.5, 0.5], up=[0, 0, 1], fov=20)
    area = pixel_size(st, 10.0, 200) ** 2
    assert sc.column(st, 200, 200).sum() * area == pytest.approx(p[6][:3000].sum(), rel=0.03)
    assert sc.column(st, 200, 200, layer="stars").sum() * area == pytest.approx(p[6][3000:].sum(), rel=0.03)
    v = make_preview("ramses", d, 500, ("stars",))
    assert len(v["pos"]) == 500 and v["weight"].sum() == pytest.approx(p[6][:3000].sum()) and v["layers"]["stars"]["nalive"] == 1000
