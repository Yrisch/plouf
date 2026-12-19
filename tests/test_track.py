# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""Particles and groups followed through the dumps (path/track/) and cameras following them."""

import json
import types

import numpy as np
import pytest
from phantom import write_dump

from plouf.path.track import (Cancelled, build_target, is_sink, make_target, methods_for, pick_center, target_key,
                               target_method)
from plouf.path.track.group import GroupTrack

DT = 0.1
V = np.array([2.0, -1.0, 0.5])  # clump velocity [code units]
C0 = np.array([3.0, 0.0, 0.0])


@pytest.fixture(scope="module")
def clump(tmp_path_factory):
    """
    A clump of 300 particles moving at V through 2000 still ones (1 pc = 1 code unit).
    Dump 2: 40 clump particles accreted; dump 3: the slots shuffled (ids follow);
    dump 4: a small dump (single precision, no ids, no velocities).
    """
    d = tmp_path_factory.mktemp("clump")
    rng = np.random.default_rng(3)
    nc, nb = 300, 2000
    base = np.r_[C0 + rng.normal(scale=0.2, size=(nc, 3)), rng.uniform(-10, 10, size=(nb, 3)) * [0.5, 1, 1] - [5, 0, 0]]  # x < 0: away from the clump
    member = np.r_[np.ones(nc, bool), np.zeros(nb, bool)]
    n = nc + nb
    iorig = np.arange(1, n + 1)
    vel = np.where(member[:, None], V, 0.0)
    dead = np.zeros(n, bool)
    dumps, truth = [], []
    for i in range(5):
        pos = base + vel * DT * i
        if i >= 2:
            dead[:40] = True
        order = rng.permutation(n) if i == 3 else np.arange(n)  # slot -> particle
        h = np.where(dead, -0.05, 0.05)[order].astype(np.float32)
        gas = {"x": pos[order, 0], "y": pos[order, 1], "z": pos[order, 2], "h": h}
        if i < 4:
            gas.update(iorig=iorig[order], vx=vel[order, 0], vy=vel[order, 1], vz=vel[order, 2])
        f = str(d / f"clump_{i:05d}")
        write_dump(f, DT * i, gas, None, single=(i == 4))
        dumps.append(f)
        alive = member & ~dead
        truth.append((pos[alive].mean(axis=0), int(alive.sum())))
    return types.SimpleNamespace(dumps=dumps, truth=truth, n=nc)


def make_group(layer, dump, center, radius_pc):
    return make_target("group", layer, dump, center, radius_pc)


def group():
    return make_group("gas", 0, C0, 1.5)  # catches the whole clump (sigma 0.2 pc), none of the background near it


def test_group_track_follows_the_members(clump):
    """Centre of mass of the members alive in each dump: slots read, moved slots found by id, small dumps by slot."""
    tr = GroupTrack.build(clump.dumps, group())
    assert tr.n == clump.n
    for i, (c, alive) in enumerate(clump.truth):
        tol = 1e-5 if i == 4 else 1e-10  # single precision
        np.testing.assert_allclose(tr.pos_raw[i], c, atol=tol)
        assert tr.count[i] == alive
        np.testing.assert_allclose(tr.position(i), c, atol=tol)  # exact at the dumps
    mid = tr.position(0.5)  # no accretion between dumps 0 and 1: moving at V, Hermite with the members' velocity
    np.testing.assert_allclose(mid, clump.truth[0][0] + V * DT * 0.5, atol=1e-10)
    np.testing.assert_allclose(tr._vel[4], V, atol=1e-4)  # the small dump: finite differences
    assert "300 gas elements within 1.5 pc, 260 left" == tr.describe(2)


def test_group_track_is_cached(clump, monkeypatch):
    a = GroupTrack.build(clump.dumps, group())
    import plouf.path.track.group as T

    monkeypatch.setattr(T, "get_reader", lambda fmt: pytest.fail("read again"))
    b = GroupTrack.build(clump.dumps, group())
    np.testing.assert_array_equal(a.pos_raw, b.pos_raw)
    assert b.n == a.n and b.key == a.key


def test_group_errors_and_cancel(clump):
    with pytest.raises(ValueError, match="no gas element"):
        GroupTrack.build(clump.dumps, make_group("gas", 0, [100, 100, 100], 0.5))
    with pytest.raises(ValueError, match="no layer"):
        GroupTrack.build(clump.dumps, make_group("dust/0", 0, C0, 1))
    with pytest.raises(Cancelled):
        GroupTrack.build(clump.dumps, group(), cancelled=lambda: True, use_cache=False)


def test_target_keys_and_methods():
    k = target_key(group())
    assert target_method(k) == "group" and target_method(3) == "sink" and is_sink(3) and not is_sink(k)
    assert k == target_key(make_group("gas", 0, C0 * (1 + 1e-14), 1.5))  # rounding noise
    assert k != target_key(make_group("gas", 0, C0, 2.0)) and k != target_key(make_group("gas", 1, C0, 1.5))
    p = target_key(make_target("particle", "gas", 0, C0))
    assert target_method(p) == "particle" and p.split(":")[1] != k.split(":")[1]
    assert methods_for(["sph"]) == ["particle", "group"] and methods_for(["points", "sph"]) == ["sink", "particle", "group"]
    assert methods_for(["amr"]) == []  # a kind without methods: nothing to follow


def test_particle_track(clump):
    """One particle: its own position and velocity, through moved slots and the small dump; held once accreted."""
    tr = build_target(clump.dumps, make_target("particle", "gas", 0, C0 + [0.05, 0, 0]))
    first = build_target(clump.dumps, make_target("particle", "gas", 0, C0 + [0.05, 0, 0]))  # the cache
    np.testing.assert_array_equal(tr.pos_raw, first.pos_raw)
    p0 = tr.position(0)
    assert np.linalg.norm(p0 - C0) < 0.2
    for i in range(5):
        np.testing.assert_allclose(tr.position(i), p0 + V * DT * i, atol=1e-5 if i == 4 else 1e-10)  # a clump particle
    np.testing.assert_allclose(tr.position(1.5), p0 + V * DT * 1.5, atol=1e-10)  # Hermite with its velocity
    assert tr.alive.all() and tr.describe(1) == "gas particle"


def test_particle_held_once_accreted(clump):
    # the clump's first 40 particles are accreted at dump 2: pick one of them at dump 0
    from plouf.data.readers import get_reader

    lay = get_reader("phantom").open(clump.dumps[0])["gas"]
    p = lay.get("pos")["pos"][0]
    tr = build_target(clump.dumps, make_target("particle", "gas", 0, p))
    assert list(tr.alive) == [True, True, False, False, False]
    np.testing.assert_allclose(tr.position(4), tr.position(1), atol=1e-12)
    assert "gone" in tr.describe(3)


def test_pick_center():
    """The heaviest clump along the ray, at its centre of mass; nothing when the ray misses."""
    rng = np.random.default_rng(1)
    near = np.array([0, 0, 5.0]) + rng.normal(scale=0.1, size=(100, 3))
    far = np.array([0.2, 0, 12.0]) + rng.normal(scale=0.1, size=(400, 3))
    behind = np.array([0, 0, -5.0]) + rng.normal(scale=0.1, size=(1000, 3))
    pos = np.r_[near, far, behind]
    c = pick_center(pos, 1.0, [0, 0, 0], [0, 0, 1], 0.5)
    np.testing.assert_allclose(c, far.mean(axis=0), atol=1e-12)
    w = np.r_[np.full(100, 10.0), np.ones(1400)]  # heavier near clump
    np.testing.assert_allclose(pick_center(pos, w, [0, 0, 0], [0, 0, 1], 0.5), near.mean(axis=0), atol=1e-12)
    assert pick_center(pos, 1.0, [0, 0, 0], [1, 0, 0], 0.5) is None


def test_camera_follows_a_group(clump):
    """Look at / ride along a group: the path frame of the group, like a sink's; groups saved with the keys that follow them."""
    from plouf.path.camera import CamState
    from plouf.path.campath import CameraPath, Keyframe

    tr = GroupTrack.build(clump.dumps, group())
    key = tr.key
    p = CameraPath(dumps=clump.dumps, targets={key: group(), "group:unused": make_group("gas", 1, C0, 1)})
    p.set_target_track(key, tr)
    a0, a4 = tr.position(0), tr.position(4)
    off = np.array([0.0, -4.0, 1.0])
    p.keyframes = [Keyframe(0, CamState(pos=a0 + off, target=a0, up=[0, 0, 1], dump=0, follow=key, ride=True)),
                   Keyframe(4, CamState(pos=a4 + off, target=a4, up=[0, 0, 1], dump=4, follow=key, ride=True))]  # fmt: skip
    p.sort()
    for t in np.linspace(0, 4, 9):
        st = p.evaluate(t)
        np.testing.assert_allclose(st.target, tr.position(st.dump), atol=1e-9)
        np.testing.assert_allclose(st.pos - st.target, off, atol=1e-9)
        assert st.follow == key and st.ride
    d = json.loads(json.dumps(p.to_dict()))
    assert list(d["targets"]) == [key] and d["keyframes"][0]["follow"] == key
    q = CameraPath.from_dict(d)
    assert q.targets == {key: group()} and q.keyframes[0].state.follow == key
    d["groups"] = {key: {k: v for k, v in group().items() if k != "method"}}  # a file of 1d5061b
    del d["targets"]
    assert CameraPath.from_dict(d).targets == {key: group()}
    assert not q.has(key) and q.anchor(key, 0) is None  # its track not read yet


def test_a_group_ends_where_its_part_is_gone(tmp_path):
    """The part picked is accreted: the group is held from there, it does not jump to members far away."""
    rng = np.random.default_rng(5)
    a = np.array([0.0, 0, 0]) + rng.normal(scale=0.1, size=(200, 3))  # the part picked
    b = np.array([0.8, 0, 0]) + rng.normal(scale=0.1, size=(100, 3))  # more members, 0.8 pc away (within 1 pc of the point)
    pos = np.r_[a, b]
    dumps = []
    for i in range(4):
        h = np.full(len(pos), 0.05, np.float32)
        if i >= 2:
            h[:200] = -0.05  # part a accreted
        f = str(tmp_path / f"d_{i:05d}")
        write_dump(f, DT * i, {"x": pos[:, 0], "y": pos[:, 1], "z": pos[:, 2], "h": h, "iorig": np.arange(1, len(pos) + 1)})
        dumps.append(f)
    tr = GroupTrack.build(dumps, make_group("gas", 0, [0.0, 0, 0], 0.5))  # members: a and the near side of b
    np.testing.assert_allclose(tr.position(1), a[np.linalg.norm(a, axis=1) < 0.5].mean(axis=0), atol=0.05)
    assert list(tr.alive) == [True, True, False, False]
    np.testing.assert_allclose(tr.position(3), tr.position(1), atol=1e-12)  # held: not moved to what is left of b
    assert "gone" in tr.describe(3)
