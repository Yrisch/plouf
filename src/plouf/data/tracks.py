# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""
Trajectories of what a camera can follow through the dumps (path/campath.py).

A target is either a sink (an int: its id, data/sinktracks.py) or a group of elements of
a layer (a str, "group:<hash>"): the elements alive within a physical radius of a point
at one dump, followed through every dump by the centre of the part of them picked: in
each dump the centre of mass of the members within the radius of the centre, moved there
(mean shift) from the previous dump's centre carried by the group's velocity, dump after
dump from the group's own, forwards and backwards. The centre so stays on the part of the
group picked while it lasts (members spread elsewhere or accreted do not drag it). The
group is gone (held at its last place, like a dead sink) from the first dump where no
member is left within the radius of where it should be, or too few members are alive
(constants.GROUP_MIN_ALIVE): it never jumps to other members far away. Groups work with any layer that gives
positions (data/model.py standard quantities), whatever the paradigm.

A group is read cheaply: its members' slots only (Layer.get(at=)), checked against their
permanent ids where the dump has them, several dumps at a time; the track is cached in
~/.cache/plouf/ like the sink tracks. Between dumps positions are cubic Hermite with the
velocities (the members' mean velocity, else finite differences of the centre).
"""

import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

from ..constants import GROUP_MIN_ALIVE, PC_CM
from .readers import get_reader, resolve_format

GROUP_PREFIX = "group:"
READ_THREADS = 4  # dumps read at once while building a group track (I/O bound: ~2x faster than one)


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


# ---------------------------------------------------------------------- groups


def is_group(target):
    return isinstance(target, str) and target.startswith(GROUP_PREFIX)


def make_group(layer, dump, center, radius_pc):
    """
    A group definition (saved in path files): the elements of a layer alive within
    radius_pc [pc] of center [code units] at dump index dump.
    """
    return {"layer": str(layer), "dump": int(dump), "center": [float(x) for x in center], "radius_pc": float(radius_pc)}


def group_key(group):
    """The target of a group: "group:<hash of its definition>" (the same group gives the same key in both modes)."""
    g = make_group(**group)
    g["center"] = [float(f"{x:.9g}") for x in g["center"]]
    return GROUP_PREFIX + hashlib.sha1(json.dumps(g, sort_keys=True).encode()).hexdigest()[:10]


def pick_center(pos, weight, origin, direction, radius, iterations=4):
    """
    The point a click picks in a cloud of points (a preview sample: pos (n, 3), weight (n,)
    or a scalar): among the points within radius of the ray origin + s direction (s > 0),
    the heaviest stretch of the ray (bins of one radius), refined to the centre of mass of
    the points within radius of it. None when the ray meets no point. Same units as pos.
    """
    pos = np.asarray(pos, dtype=float)
    w = np.broadcast_to(np.asarray(weight, dtype=float), (len(pos),))
    d = np.asarray(direction, dtype=float)
    d = d / np.linalg.norm(d)
    rel = pos - np.asarray(origin, dtype=float)
    s = rel @ d
    near = (s > 0) & (np.sum(rel**2, axis=1) - s**2 < radius**2)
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


class Cancelled(Exception):
    pass


def _cache_file(dumps, fmt, key):
    from .sinktracks import _cache_key

    base = os.environ.get("XDG_CACHE_HOME", os.path.expanduser("~/.cache"))
    return os.path.join(base, "plouf", f"group_{_cache_key(dumps, fmt)}_{key[len(GROUP_PREFIX):]}.npz")


class GroupTrack:
    """
    The centre of a group through the dumps (module docstring). time (ndump,) [code
    units], pos / vel (ndump, 3) [code units] (NaN where no member is alive), count
    (ndump,): members alive in each dump, n: members (at the group's dump); alive
    (ndump,): enough members left to follow (else the position is held).
    """

    def __init__(self, group, time, pos, vel, count, n, units=None):
        self.group = make_group(**group)
        self.key = group_key(group)
        self.time, self.count, self.n = np.asarray(time, float), np.asarray(count, int), int(n)
        self.pos_raw = np.asarray(pos, float)
        self.units = units or {}
        frac, least = GROUP_MIN_ALIVE
        alive = (self.count >= max(frac * self.n, least)) & np.all(np.isfinite(self.pos_raw), axis=1)
        if not alive.any():  # a small group: as long as any member is alive
            alive = (self.count > 0) & np.all(np.isfinite(self.pos_raw), axis=1)
        self.alive = alive
        self._pos = hold_dead(self.pos_raw, alive)
        vel = np.asarray(vel, float).copy()
        missing = alive & ~np.all(np.isfinite(vel), axis=1)
        if missing.any():  # dumps without velocities (e.g. small dumps): finite differences of the centre
            idx = np.flatnonzero(alive)
            if len(idx) > 1:
                g = np.gradient(self._pos[idx], self.time[idx], axis=0)
                vel[idx[missing[idx]]] = g[missing[idx]]
            else:
                vel[missing] = 0.0
        self._vel = np.where(alive[:, None], np.nan_to_num(vel), 0.0)
        self.ndump = len(self.time)

    # -- queries (the same as SinkTracks for one sink)

    def track(self, dumps):
        return hermite(self.time, self._pos, self._vel, dumps)

    def position(self, dump):
        return self.track([dump])[0]

    def describe(self, dump):
        i = int(np.clip(round(dump), 0, self.ndump - 1))
        g = self.group
        left = f", {self.count[i]} left" if self.count[i] != self.n else ""
        gone = "" if self.alive[i] else " (gone: held)"
        return f"{self.n} {g['layer']} elements within {g['radius_pc']:.3g} pc{left}{gone}"

    # -- building

    @classmethod
    def build(cls, dumps, group, fmt=None, progress=None, cancelled=None, use_cache=True, threads=READ_THREADS):
        """
        Read the group through the dumps: its members at its dump (a full read of that
        dump's positions), then their slots in every dump (several dumps at a time), centred
        in order from the group's dump, forwards and backwards (module docstring).
        progress(i, n) after each dump; cancelled() -> True stops the build (raises
        Cancelled). ValueError: no member.
        """
        dumps = list(dumps)
        fmt = resolve_format(fmt, dumps)
        key = group_key(group)
        cp = _cache_file(dumps, fmt, key)
        if use_cache and os.path.exists(cp):
            try:
                z = np.load(cp)
                units = {k: float(z[k]) for k in ("udist", "umass", "utime") if k in z}
                return cls(group, z["time"], z["pos"], z["vel"], z["count"], int(z["n"]), units)
            except Exception:
                pass
        reader = get_reader(fmt)
        g = make_group(**group)
        d0 = reader.open(dumps[g["dump"]])
        if g["layer"] not in d0:
            raise ValueError(f"{os.path.basename(dumps[g['dump']])}: no layer {g['layer']!r}")
        lay = d0[g["layer"]]
        q = lay.get(*(w for w in ("pos", "alive", "id") if w in lay.provides))
        alive = q.get("alive", np.ones(lay.n, bool))
        r = g["radius_pc"] * PC_CM / d0.units.get("udist", PC_CM)  # [code units]
        slots = np.flatnonzero(alive & (np.sum((q["pos"] - np.asarray(g["center"])) ** 2, axis=1) < r * r))
        if not len(slots):
            raise ValueError(f"no {g['layer']} element alive within {g['radius_pc']:.3g} pc of the point")
        ids = q["id"][slots] if "id" in q else None
        real_ids = ids is not None and not np.array_equal(ids, slots)  # not the slot numbers given for want of ids

        D, k0 = len(dumps), g["dump"]
        gone = {+1: None, -1: None}  # direction -> first dump where the group is gone

        def one(i):
            if cancelled is not None and cancelled():
                raise Cancelled()
            d = reader.open(dumps[i])
            side = +1 if i >= k0 else -1
            if gone[side] is not None and (i - gone[side]) * side > 0:  # past its end: the time only
                return {"time": d.time, "pos": np.zeros((0, 3)), "vel": None, "mass": np.zeros(0)}
            return cls._members(d, g["layer"], slots, ids if real_ids else None)

        time, pos, vel, count = np.zeros(D), np.full((D, 3), np.nan), np.full((D, 3), np.nan), np.zeros(D, int)
        done = 0
        with ThreadPoolExecutor(max(int(threads), 1)) as ex:
            try:
                for chain in (range(k0, D), range(k0 - 1, -1, -1)):  # in order: each centre starts from the previous one
                    c, v, t = np.asarray(g["center"], dtype=float), np.zeros(3), None
                    for i, m in zip(chain, ex.map(one, chain)):
                        time[i] = m["time"]
                        if c is not None:
                            count[i] = len(m["pos"])  # else gone in this direction: the times only
                            found = cls._centre(m, c if t is None else c + v * (m["time"] - t), r)  # from where it should be
                            if found is None:
                                c, gone[+1 if i >= k0 else -1] = None, i
                            else:
                                c, vel[i] = found
                                pos[i], t = c, m["time"]
                                v = vel[i] if np.all(np.isfinite(vel[i])) else v
                        done += 1
                        if progress:
                            progress(done, D)
            except BaseException:
                ex.shutdown(wait=True, cancel_futures=True)
                raise
        units = {k: float(d0.units[k]) for k in ("udist", "umass", "utime") if k in d0.units}
        if use_cache:
            try:
                os.makedirs(os.path.dirname(cp), exist_ok=True)
                np.savez_compressed(cp + ".tmp.npz", time=time, pos=pos, vel=vel, count=count, n=len(slots), **units)
                os.replace(cp + ".tmp.npz", cp)
            except OSError:
                pass
        return cls(group, time, pos, vel, count, len(slots), units)

    @staticmethod
    def _centre(m, start, r, iterations=20):
        """
        (centre, mean velocity (NaN without velocities)) of members m (_members) around
        start: the centre of mass of the members within r of it [code units], moved there
        until it stays (mean shift); None when no member is within r of start.
        """
        p, w = m["pos"], m["mass"]
        inside = np.sum((p - start) ** 2, axis=1) < r * r
        if not inside.any():
            return None
        c = start
        for _ in range(iterations):
            c_new = np.average(p[inside], axis=0, weights=w[inside])
            near = np.sum((p - c_new) ** 2, axis=1) < r * r
            if not near.any():
                break
            c = c_new
            if np.array_equal(near, inside):
                break
            inside = near
        v = np.average(m["vel"][inside], axis=0, weights=w[inside]) if m["vel"] is not None else np.full(3, np.nan)
        return c, v

    @staticmethod
    def _members(dump, layer, slots, ids):
        """
        The members alive in one dump: {"time", "pos" (k, 3), "vel" (k, 3) or None, "mass"
        (k,)} [code units]; ids: their permanent ids (None: the dump's slots are trusted).
        """
        none = {"time": dump.time, "pos": np.zeros((0, 3)), "vel": None, "mass": np.zeros(0)}
        if layer not in dump:
            return none
        lay = dump[layer]
        want = [w for w in ("pos", "alive", "id", "vel", "mass") if w in lay.provides]
        at = slots[slots < lay.n]
        q = lay.get(*want, at=at)
        if ids is not None and "id" in q:
            got = q["id"]
            if not (np.array_equal(got, ids[slots < lay.n]) or np.array_equal(got, at)):
                # the elements moved in this dump: find them by id (a full read of the ids)
                every = lay.get("id")["id"]
                if not len(every):
                    return none
                order = np.argsort(every, kind="stable")
                srt = every[order]
                j = np.clip(np.searchsorted(srt, ids), 0, len(srt) - 1)
                at = order[j[srt[j] == ids]]  # the members still in the dump
                q = lay.get(*want, at=at)
        alive = np.asarray(q.get("alive", np.ones(len(at), bool)), bool)
        m = np.broadcast_to(np.asarray(q.get("mass", 1.0), dtype=float), (len(at),))[alive]
        return {"time": dump.time, "pos": np.asarray(q["pos"], dtype=float)[alive],
                "vel": np.asarray(q["vel"], dtype=float)[alive] if "vel" in q else None,
                "mass": m if m.sum() > 0 else np.ones(len(m))}  # fmt: skip
