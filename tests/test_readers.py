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
    assert isinstance(get_reader(), PhantomReader)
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
    from plouf.data.sinktracks import SinkTracks, cache_path

    assert cache_path(sim.dumps) == cache_path(sim.dumps, "phantom")
    assert SinkTracks.build(sim.dumps).nsink == 4


def test_read_sinks(sim):
    r = get_reader().read_sinks(sim.dumps[2])
    assert r["time"] == pytest.approx(0.2)
    assert r["udist"] == PC_CM and r["umass"] == MSUN_G
    assert len(r["mass"]) == 4
    np.testing.assert_allclose(r["pos"], [sink_pos(s, 2) for s in range(4)])
    np.testing.assert_allclose(r["vel"], SINK_V)
    np.testing.assert_allclose(r["mass"], SINK_M)
    np.testing.assert_allclose(r["racc"], SINK_RACC)


def test_read_gas(sim):
    g = get_reader().read_gas(sim.dumps[1])
    assert g["pos"].shape == (NGAS, 3)
    np.testing.assert_allclose(g["pos"], sim.pos)
    np.testing.assert_array_equal(g["ids"], sim.iorig)
    assert g["mass"] == pytest.approx(1e-3)  # first massoftype (gas), not the repeated ones
    expected = np.ones(NGAS, bool)
    expected[sim.dead[1]] = False
    np.testing.assert_array_equal(g["alive"], expected)


def test_small_dump_single_precision(sim):
    """The last synthetic dump is written with single precision default reals."""
    g = get_reader().read_gas(sim.dumps[-1])
    np.testing.assert_allclose(g["pos"], sim.pos, rtol=1e-6)
    s = get_reader().read_sinks(sim.dumps[-1])
    np.testing.assert_allclose(s["pos"], [sink_pos(k, 4) for k in range(4)], rtol=1e-6)


def test_itype_keeps_gas_only(tmp_path):
    n = 10
    gas = {"x": np.arange(n), "y": np.zeros(n), "z": np.zeros(n), "h": np.ones(n, np.float32),
           "iorig": np.arange(n) + 1, "itype": np.array([1] * 7 + [2] * 3)}  # fmt: skip
    f = tmp_path / "dump"
    write_dump(f, 0.0, gas)
    g = get_reader().read_gas(f)
    np.testing.assert_array_equal(g["alive"], [True] * 7 + [False] * 3)
    s = get_reader().read_sinks(f)  # no sink block
    assert s["pos"].shape == (0, 3) and len(s["mass"]) == 0
