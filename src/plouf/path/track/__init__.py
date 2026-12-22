# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""
What a camera can follow through the dumps: targets, and how their trajectories are read.

A target is what CamState.follow holds:

    a sink        an int, its id (sinks.py: every sink of every dump, read at once)
    a particle    "particle:<hash>": one element of a layer, the one nearest the point
                  picked at one dump, followed by its slot (particle.py)
    a group       "group:<hash>": the elements of a layer within a radius of the point
                  picked, followed by the centre of the part of them picked (group.py)

Particles and groups are defined by a dict (make_target: method, layer, dump, centre,
radius), kept by the camera path (CameraPath.targets, saved with the keys that follow
them); the key is a hash of it, so the same pick gives the same target in both modes.

Which methods a layer offers depends on its kind (KIND_METHODS): following one cell of an
AMR grid makes no sense, following an SPH particle or a sink does. A new paradigm lists
its methods there, or adds a module here for a method of its own.

This package is the only part of path/ that reads dumps, through data/ (the layers'
standard quantities, Layer.get(at=) for a few elements). Every trajectory answers the
same queries (Track): smooth positions at fractional dump indices, cubic Hermite with the
velocities, exact at the dumps; where the target is gone (accreted, dispersed) it is held
at its nearest place where it was there.
"""

import hashlib
import json
import os

import numpy as np

METHODS = {"sink": "Sink", "particle": "Particle", "group": "Group"}  # method -> UI name
KIND_METHODS = {"points": ("sink",), "sph": ("particle", "group"), "particles": ("particle", "group")}  # layer kind -> methods it offers
PICK_PIXELS = 8.0  # a particle is picked within this many pixels of the click (at the camera's target distance)


def methods_for(kinds):
    """The methods the layers of these kinds offer, in METHODS order."""
    offered = {m for k in kinds for m in KIND_METHODS.get(k, ())}
    return [m for m in METHODS if m in offered]


# ---------------------------------------------------------------------- targets


def make_target(method, layer, dump, center, radius_pc=None):
    """
    The definition of a particle or a group (saved in path files): method ("particle",
    "group"), the layer, the dump index it was picked in, the point picked [code units]
    and, for a group, its radius [pc].
    """
    t = {"method": str(method), "layer": str(layer), "dump": int(dump), "center": [float(x) for x in center]}
    if method == "group":
        t["radius_pc"] = float(radius_pc)
    return t


def target_key(target):
    """"<method>:<hash of the definition>" (rounded so that float noise gives the same key)."""
    t = make_target(**target)
    method = t.pop("method")
    t["center"] = [float(f"{x:.9g}") for x in t["center"]]
    return f"{method}:" + hashlib.sha1(json.dumps(t, sort_keys=True).encode()).hexdigest()[:10]


def target_method(target):
    """"sink", "particle" or "group" (None: no target)."""
    if target is None:
        return None
    if isinstance(target, str):
        return target.split(":", 1)[0]
    return "sink"


def is_sink(target):
    return target is not None and not isinstance(target, str)


def pick_center(pos, weight, origin, direction, radius, iterations=4, start=0.0):
    """
    The point a click picks in a cloud of points (a preview sample: pos (n, 3), weight (n,)
    or a scalar): among the points within radius of the ray origin + s direction (s > start),
    the heaviest stretch of the ray (bins of one radius), refined to the centre of mass of
    the points within radius of it. None when the ray meets no point. Same units as pos.
    """
    pos = np.asarray(pos, dtype=float)
    w = np.broadcast_to(np.asarray(weight, dtype=float), (len(pos),))
    d = np.asarray(direction, dtype=float)
    d = d / np.linalg.norm(d)
    rel = pos - np.asarray(origin, dtype=float)
    s = rel @ d
    near = (s > start) & (np.sum(rel**2, axis=1) - s**2 < radius**2)
    if not near.any() or not np.isfinite(radius) or radius <= 0:
        return None
    sn, wn = s[near], w[near]
    k = np.floor((sn - sn.min()) / radius).astype(int)
    best = int(np.argmax(np.bincount(k, weights=wn)))
    c = np.asarray(origin, dtype=float) + d * np.average(sn[k == best], weights=wn[k == best] + 1e-300)
    for _ in range(iterations):  # mean shift: the centre of mass of what is around
        inside = np.sum((pos - c) ** 2, axis=1) < radius**2
        if not inside.any():
            break
        c = np.average(pos[inside], axis=0, weights=w[inside] + 1e-300)
    return c


# ---------------------------------------------------------------------- trajectories


class Cancelled(Exception):
    pass


def hermite(time, P, V, f):
    """
    Cubic Hermite through values P (ndump, ...) with time derivatives V at fractional dump
    indices f (m,): (m, ...) values, exact at integers; dump times give the tangents' scale.
    """
    ndump = len(P)
    f = np.clip(np.atleast_1d(np.asarray(f, dtype=float)), 0, ndump - 1)
    if ndump == 1:
        return np.repeat(P[:1], len(f), axis=0)
    i = np.minimum(np.floor(f).astype(int), ndump - 2)
    s = (f - i).reshape((-1,) + (1,) * (P.ndim - 1))
    dt = (time[i + 1] - time[i]).reshape(s.shape)
    dt = np.where(np.isfinite(dt) & (dt > 0), dt, 0.0)
    p0, p1 = P[i], P[i + 1]
    m0, m1 = V[i] * dt, V[i + 1] * dt
    h00 = 2 * s**3 - 3 * s**2 + 1
    h10 = s**3 - 2 * s**2 + s
    h01 = -2 * s**3 + 3 * s**2
    h11 = s**3 - s**2
    return h00 * p0 + h10 * m0 + h01 * p1 + h11 * m1


def hold_dead(pos, alive):
    """pos (ndump, 3) with the rows where the target is not alive replaced by its nearest alive position (0 if never)."""
    out = pos.copy()
    idx = np.flatnonzero(alive)
    if len(idx) == 0:
        out[:] = 0.0
        return out
    d = np.arange(len(pos))
    near = idx[np.clip(np.searchsorted(idx, d), 0, len(idx) - 1)]
    prev = idx[np.clip(np.searchsorted(idx, d, side="right") - 1, 0, len(idx) - 1)]
    choose = np.where(np.abs(near - d) <= np.abs(prev - d), near, prev)
    dead = ~alive
    out[dead] = pos[choose[dead]]
    return out


def dumps_key(dumps, fmt):
    """A hash of the dump files (names, sizes, dates) and their format: the name of their caches."""
    h = hashlib.sha1(f"{fmt}\n".encode())
    for d in dumps:
        try:
            st = os.stat(d)
            h.update(f"{d}|{st.st_size}|{int(st.st_mtime)}\n".encode())
        except OSError:
            h.update(f"{d}|missing\n".encode())
    return h.hexdigest()[:20]


def cache_file(name):
    base = os.environ.get("XDG_CACHE_HOME", os.path.expanduser("~/.cache"))
    return os.path.join(base, "plouf", name)


class Track:
    """
    The trajectory of one target that is not a sink (a particle, a group): time (ndump,)
    [code units], pos_raw / vel (ndump, 3) [code units] (NaN where it is gone), alive
    (ndump,) where it is followed (elsewhere held at its nearest place). Velocities missing
    (dumps without them) come from finite differences of the positions.
    """

    def __init__(self, target, time, pos, vel, alive, units=None):
        self.target = make_target(**target)
        self.key = target_key(target)
        self.time = np.asarray(time, float)
        self.pos_raw = np.asarray(pos, float)
        self.units = units or {}
        alive = np.asarray(alive, bool) & np.all(np.isfinite(self.pos_raw), axis=1)
        self.alive = alive
        self._pos = hold_dead(self.pos_raw, alive)
        vel = np.asarray(vel, float).copy()
        missing = alive & ~np.all(np.isfinite(vel), axis=1)
        if missing.any():
            idx = np.flatnonzero(alive)
            if len(idx) > 1:
                g = np.gradient(self._pos[idx], self.time[idx], axis=0)
                vel[idx[missing[idx]]] = g[missing[idx]]
            else:
                vel[missing] = 0.0
        self._vel = np.where(alive[:, None], np.nan_to_num(vel), 0.0)
        self.ndump = len(self.time)

    def track(self, dumps):
        """Smooth positions (m, 3) at fractional dump indices."""
        return hermite(self.time, self._pos, self._vel, dumps)

    def position(self, dump):
        return self.track([dump])[0]

    def describe(self, dump):
        raise NotImplementedError


def build_target(dumps, target, fmt=None, progress=None, cancelled=None, use_cache=True):
    """The Track of a particle or a group through these dumps (see their modules); ValueError if it cannot be."""
    method = target["method"]
    if method == "particle":
        from .particle import ParticleTrack as cls
    elif method == "group":
        from .group import GroupTrack as cls
    else:
        raise ValueError(f"no tracking method {method!r}")
    return cls.build(dumps, target, fmt=fmt, progress=progress, cancelled=cancelled, use_cache=use_cache)


def read_members(dump, layer, slots, ids):
    """
    Some elements of a layer in one dump, those alive: {"time" (its clock), "pos" (k, 3), "vel" (k, 3)
    or None, "mass" (k,)} [code units]. slots: their indices at the dump they were picked
    in; ids: their permanent ids there (None: the dump's slots are trusted). Where the ids
    at the slots are neither those ids nor the slot numbers (a dump without permanent ids
    gives those), the elements moved: they are found by id with a full read of the ids.
    """
    none = {"time": dump.clock, "pos": np.zeros((0, 3)), "vel": None, "mass": np.zeros(0)}
    if layer not in dump:
        return none
    lay = dump[layer]
    want = [w for w in ("pos", "alive", "id", "vel", "mass") if w in lay.provides]
    inside = slots < lay.n
    at = slots[inside]
    q = lay.get(*want, at=at)
    if ids is not None and "id" in q:
        got = q["id"]
        if not (np.array_equal(got, ids[inside]) or np.array_equal(got, at)):
            every = lay.get("id")["id"]
            if not len(every):
                return none
            order = np.argsort(every, kind="stable")
            srt = every[order]
            j = np.clip(np.searchsorted(srt, ids), 0, len(srt) - 1)
            at = order[j[srt[j] == ids]]  # the elements still in the dump
            q = lay.get(*want, at=at)
    alive = np.asarray(q.get("alive", np.ones(len(at), bool)), bool)
    m = np.broadcast_to(np.asarray(q.get("mass", 1.0), dtype=float), (len(at),))[alive]
    return {"time": dump.clock, "pos": np.asarray(q["pos"], dtype=float)[alive],
            "vel": np.asarray(q["vel"], dtype=float)[alive] if "vel" in q else None,
            "mass": m if m.sum() > 0 else np.ones(len(m))}  # fmt: skip


def pick_elements(reader, dumps, target):
    """
    The elements a target was picked as, at its dump: (Dump, slots, ids or None, real_ids).
    A group: those alive within its radius of the point; a particle: the alive one nearest
    the point. ValueError: no layer, or nothing there.
    """
    from ...constants import PC_CM

    d0 = reader.open(dumps[target["dump"]])
    name = target["layer"]
    if name not in d0:
        raise ValueError(f"{os.path.basename(dumps[target['dump']])}: no layer {name!r}")
    lay = d0[name]
    q = lay.get(*(w for w in ("pos", "alive", "id") if w in lay.provides))
    alive = q.get("alive", np.ones(lay.n, bool))
    d2 = np.sum((q["pos"] - np.asarray(target["center"])) ** 2, axis=1)
    if target["method"] == "group":
        r = target["radius_pc"] * PC_CM / d0.units.get("udist", PC_CM)
        slots = np.flatnonzero(alive & (d2 < r * r))
        if not len(slots):
            raise ValueError(f"no {name} element alive within {target['radius_pc']:.3g} pc of the point")
    else:
        if not alive.any():
            raise ValueError(f"no {name} element alive in this dump")
        slots = np.array([int(np.argmin(np.where(alive, d2, np.inf)))])
    ids = q["id"][slots] if "id" in q else None
    real_ids = ids is not None and not np.array_equal(ids, slots)  # not the slot numbers given for want of ids
    return d0, slots, ids, real_ids
