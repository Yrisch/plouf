# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

import numpy as np
import pytest
from conftest import NGAS, SINK_M, SINK_RACC, SINK_V, sink_pos
from phantom import write_dump

from plouf.constants import MSUN_G, PC_CM
from plouf.data.readers import READERS, detect, get_reader, resolve_format
from plouf.data.readers.phantom import PhantomReader


def test_registry():
    assert isinstance(get_reader("phantom"), PhantomReader)
    assert isinstance(get_reader("phantom"), PhantomReader)
    assert "phantom" in READERS
    with pytest.raises(ValueError, match="unknown dump format 'gadget'.*phantom"):
        get_reader("gadget")


def test_the_format_is_detected_from_the_dumps(sim, tmp_path):
    assert detect(sim.dumps[0]) == "phantom" and detect(sim.dumps[-1]) == "phantom"  # full and small (single precision)
    assert isinstance(get_reader(path=sim.dumps[-1]), PhantomReader)
    assert resolve_format(None, sim.dumps) == "phantom" and resolve_format("phantom", ["/not/read"]) == "phantom"
    for name, data in (("empty", b""), ("text", b"SPH dump? " * 20), ("other_fortran", b"\x18\x00\x00\x00" + bytes(40))):
        f = tmp_path / name
        f.write_bytes(data)
        with pytest.raises(ValueError, match="not a dump plouf can read"):
            detect(str(f))
    with pytest.raises(ValueError):
        detect(str(tmp_path / "missing"))


def test_sink_tracks_detect_the_format(sim):
    """No format given (path files need no "format"): the sink tracks and their cache detect it from the dumps."""
    from plouf.path.track.sinks import SinkTracks, cache_path

    assert cache_path(sim.dumps) == cache_path(sim.dumps, "phantom")
    assert SinkTracks.build(sim.dumps).nsink == 4


def test_read_sinks(sim):
    r = get_reader("phantom").read_sinks(sim.dumps[2])
    assert r["time"] == pytest.approx(0.2)
    assert r["udist"] == PC_CM and r["umass"] == MSUN_G
    assert len(r["mass"]) == 4
    np.testing.assert_allclose(r["pos"], [sink_pos(s, 2) for s in range(4)])
    np.testing.assert_allclose(r["vel"], SINK_V)
    np.testing.assert_allclose(r["mass"], SINK_M)
    np.testing.assert_allclose(r["racc"], SINK_RACC)


def test_read_gas(sim):
    g = get_reader("phantom").read_gas(sim.dumps[1])
    assert g["pos"].shape == (NGAS, 3)
    np.testing.assert_allclose(g["pos"], sim.pos)
    np.testing.assert_array_equal(g["ids"], sim.iorig)
    assert g["mass"] == pytest.approx(1e-3)  # first massoftype (gas), not the repeated ones
    expected = np.ones(NGAS, bool)
    expected[sim.dead[1]] = False
    np.testing.assert_array_equal(g["alive"], expected)


def test_small_dump_single_precision(sim):
    """The last synthetic dump is written with single precision default reals."""
    g = get_reader("phantom").read_gas(sim.dumps[-1])
    np.testing.assert_allclose(g["pos"], sim.pos, rtol=1e-6)
    s = get_reader("phantom").read_sinks(sim.dumps[-1])
    np.testing.assert_allclose(s["pos"], [sink_pos(k, 4) for k in range(4)], rtol=1e-6)


def test_itype_keeps_gas_only(tmp_path):
    n = 10
    gas = {"x": np.arange(n), "y": np.zeros(n), "z": np.zeros(n), "h": np.ones(n, np.float32),
           "iorig": np.arange(n) + 1, "itype": np.array([1] * 7 + [2] * 3)}  # fmt: skip
    f = tmp_path / "dump"
    write_dump(f, 0.0, gas)
    g = get_reader("phantom").read_gas(f)  # the gas layer: the type 1 particles only
    np.testing.assert_array_equal(g["alive"], [True] * 7)
    np.testing.assert_array_equal(g["ids"], np.arange(7) + 1)
    s = get_reader("phantom").read_sinks(f)  # no sink block
    assert s["pos"].shape == (0, 3) and len(s["mass"]) == 0


# ---------------------------------------------------------------------- layers (data/model.py)


def test_layers_of_a_dump(sim):
    from plouf.data.readers.phantom import PhantomReader

    d = PhantomReader().open(sim.dumps[2])
    assert d.format == "phantom" and d.time == pytest.approx(0.2) and d.units["udist"] == pytest.approx(PC_CM)
    assert list(d.layers) == ["gas", "sinks"]
    gas, sk = d["gas"], d["sinks"]
    assert (gas.kind, gas.n, sk.kind, sk.n) == ("sph", NGAS, "points", 4)
    assert {"x", "y", "z", "h", "iorig", "vx"} <= gas.fields.keys() and gas.meta["mass"] == pytest.approx(1e-3)
    assert gas.fields["x"].dims == (1, 0, 0) and gas.fields["vx"].dims == (1, 0, -1) and gas.fields["iorig"].dims is None
    assert sk.fields["m"].dims == (0, 1, 0)
    got = gas.read("h")  # only what is asked
    assert list(got) == ["h"] and got["h"].shape == (NGAS,) and (got["h"] < 0).sum() == 300  # 150 accreted per dump
    np.testing.assert_allclose(np.stack(list(sk.read("x", "y", "z").values()), axis=1)[3], sink_pos(3, 2))
    with pytest.raises(KeyError, match="no field 'rho'"):
        gas.read("x", "rho")
    assert d.of_kind("sph") == [gas]


def test_particle_types_dust_extra_and_unknown_blocks(tmp_path):
    """Generic layers: a layer per particle type (dust named from the header), more arrays of the same
    particles as fields, a block plouf cannot interpret as a layer of unknown kind."""
    from phantom import DEFAULT_REAL, INT, REAL4

    from plouf.data.readers.phantom import PhantomReader

    n = 60
    itype = np.repeat(np.array([1, 7, 8, 4], np.int8), 15)  # gas, two dust sizes, a type without a name
    g = {"x": np.arange(n, dtype=float), "y": np.zeros(n), "z": np.zeros(n), "h": np.full(n, 0.1, np.float32),
         "iorig": np.arange(n), "itype": itype}  # fmt: skip
    f = tmp_path / "mix"
    write_dump(str(f), 1.0, g, massoftype=[1e-3, 0, 0, 5.0, 0, 0, 2e-4, 3e-4],
               header={INT: [("idust", 7), ("ndustlarge", 2)], DEFAULT_REAL: [("grainsize", 1e-4), ("grainsize", 1e-2)]},
               gas_extra=[(REAL4, "dustfrac", np.full(n, 0.1)), (REAL4, "dustfrac", np.full(n, 0.2))],
               blocks=[(n, {REAL4: [("Bx", np.arange(n)), ("By", np.zeros(n))]}),  # MHD-like: same particles
                       (7, {DEFAULT_REAL: [("q", np.arange(7))]})])  # fmt: skip
    d = PhantomReader().open(str(f))
    assert list(d.layers) == ["gas", "type4", "dust/0", "dust/1", "block2"]  # by particle type, then the blocks
    assert [d[k].n for k in d.layers] == [15, 15, 15, 15, 7]
    assert [d[k].kind for k in d.layers] == ["sph", "sph", "sph", "sph", "unknown"]
    assert [d[k].meta["itype"] for k in ("gas", "type4", "dust/0", "dust/1")] == [1, 4, 7, 8]
    assert d["dust/1"].meta == {"itype": 8, "mass": 3e-4, "grainsize": 1e-2}
    assert d["type4"].meta["mass"] == 5.0
    np.testing.assert_array_equal(d["dust/0"].read("x")["x"], np.arange(15, 30))  # the slots of its type
    np.testing.assert_array_equal(d["dust/1"].read("Bx")["Bx"], np.arange(30, 45))  # extra block: per particle
    fr = d["gas"].read("dustfrac", "dustfrac#2")  # a tag written twice
    assert fr["dustfrac"][0] == pytest.approx(0.1) and fr["dustfrac#2"][0] == pytest.approx(0.2)
    np.testing.assert_array_equal(d["block2"].read("q")["q"], np.arange(7))
    r = PhantomReader().read_gas(str(f))  # the gas only
    assert len(r["h"]) == 15 and r["mass"] == pytest.approx(1e-3)


def test_standard_quantities(sim):
    """Phantom's conventions stay in its reader: the rest of plouf asks the layers for standard quantities."""
    from plouf.data.readers.phantom import PhantomReader

    d = PhantomReader().open(sim.dumps[2])
    gas, sk = d["gas"], d["sinks"]
    assert {"pos", "size", "alive", "id", "mass"} <= set(gas.provides) and "vel" in sk.provides
    q = gas.get("size", "alive", "id", "mass")
    h = gas.read("h")["h"]
    np.testing.assert_array_equal(q["alive"], h > 0)
    np.testing.assert_array_equal(q["size"], np.abs(h))
    np.testing.assert_array_equal(q["id"], gas.read("iorig")["iorig"])
    assert q["mass"] == pytest.approx(1e-3)
    s = sk.get("pos", "id", "alive", "size")
    np.testing.assert_array_equal(s["id"], np.arange(4))  # sinks keep their slot
    np.testing.assert_allclose(s["pos"][3], sink_pos(3, 2))
    assert s["pos"].dtype == np.float64
    with pytest.raises(KeyError, match="does not give 'temperature'"):
        gas.get("temperature")


def test_generic_read_sinks_by_id():
    """A reader whose sinks come in any order with sparse ids: row i of read_sinks is the sink of id i."""
    from plouf.data.model import Dump, Layer
    from plouf.data.readers.base import DumpReader

    def standard(what, at=None):
        q = {"pos": np.array([[1.0, 0, 0], [2.0, 0, 0], [3.0, 0, 0]]), "mass": np.array([1.0, 2.0, 3.0]),
             "id": np.array([4, 0, 2]), "alive": np.array([True, True, False]), "size": np.array([0.1, 0.2, 0.3])}  # fmt: skip
        return {k: q[k] for k in what}

    sinks = Layer("stars", "points", 3, {}, None, {}, standard, ("pos", "mass", "id", "alive", "size"))

    class Fake(DumpReader):
        def open(self, path):
            return Dump(path, "fake", 1.0, {"udist": 1.0, "umass": 1.0, "utime": 1.0}, {"stars": sinks})

    r = Fake().read_sinks("x")
    np.testing.assert_array_equal(r["pos"][:, 0], [2, 0, 3, 0, 1])  # a dead sink keeps its place
    np.testing.assert_array_equal(r["mass"], [2, 0, 0, 0, 1])  # id 2 is dead
    np.testing.assert_array_equal(r["racc"], [0.2, 0, 0.3, 0, 0.1])
    np.testing.assert_array_equal(r["vel"], np.zeros((5, 3)))


def test_sniff_reads_the_real_first_record(tmp_path):
    """The first record as Phantom writes it (bytes of a real dump): 60769, real*8, 60878, version, 690706."""
    import struct

    from plouf.data.readers.phantom import PhantomReader

    real = tmp_path / "real"
    real.write_bytes(struct.pack("<i", 24) + struct.pack("<idiii", 60769, 0.0, 60878, 1, 690706) + struct.pack("<i", 24))
    assert PhantomReader.sniff(str(real))
    swapped = tmp_path / "swapped"  # 690706 right after the real: not Phantom's order
    swapped.write_bytes(struct.pack("<i", 24) + struct.pack("<idiii", 60769, 0.0, 690706, 1, 60878) + struct.pack("<i", 24))
    assert not PhantomReader.sniff(str(swapped))
