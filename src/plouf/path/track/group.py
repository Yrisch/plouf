# plouf: camera paths through SPH simulations, rendered with shamrock
# Copyright (c) 2026 the plouf authors
# SPDX-License-Identifier: CECILL-2.1
# plouf is licensed under the CeCILL 2.1 License, see LICENSE for more information

"""
Following a group: the elements of a layer alive within a radius of the point picked at
one dump (its members), followed by the centre of the part of them picked. In each dump
it is the centre of mass of the members within the radius of the centre, moved there
(mean shift) from the previous dump's centre carried by the group's velocity, dump after
dump from the group's own, forwards and backwards. The centre so stays on the part of the
group picked while it lasts: members spread elsewhere or accreted do not drag it.

The group is gone (held at its last place, like a dead sink) from the first dump where no
member is left within the radius of where it should be, or too few members are alive
(constants.GROUP_MIN_ALIVE): it never jumps to other members far away (following the
centre of mass of all the members gave 10-30 pc hops on real runs, when the gas picked is
accreted and the rest scattered).

Reading costs the members' slots only (Layer.get(at=)), READ_THREADS dumps at a time: about
100 s for 1000 dumps of 2.5M particles and a 1 pc group of 40 000 members, then cached.
"""

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ...constants import GROUP_MIN_ALIVE, PC_CM
from ...data.readers import get_reader, resolve_format
from . import Cancelled, Track, cache_file, dumps_key, make_target, pick_elements, read_members, target_key

READ_THREADS = 4  # dumps read at once (I/O bound: ~2x faster than one)


class GroupTrack(Track):
    """A group through the dumps; count (ndump,): its members alive in each dump, n: its members."""

    def __init__(self, target, time, pos, vel, count, n, units=None):
        self.count, self.n = np.asarray(count, int), int(n)
        frac, least = GROUP_MIN_ALIVE
        alive = self.count >= max(frac * self.n, least)
        if not alive.any():  # a small group: as long as any member is
            alive = self.count > 0
        super().__init__(target, time, pos, vel, alive, units)

    def describe(self, dump):
        i = int(np.clip(round(dump), 0, self.ndump - 1))
        t = self.target
        left = f", {self.count[i]} left" if self.count[i] != self.n else ""
        gone = "" if self.alive[i] else " (gone: held)"
        return f"{self.n} {t['layer']} elements within {t['radius_pc']:.3g} pc{left}{gone}"

    @classmethod
    def build(cls, dumps, target, fmt=None, progress=None, cancelled=None, use_cache=True, threads=READ_THREADS):
        """
        Read the group through the dumps (module docstring). progress(i, n) after each dump;
        cancelled() -> True stops the build (raises Cancelled). ValueError: no member.
        """
        dumps = list(dumps)
        fmt = resolve_format(fmt, dumps)
        t = make_target(**target)
        cp = cache_file(f"group_{dumps_key(dumps, fmt)}_{target_key(t).split(':', 1)[1]}.npz")
        if use_cache and os.path.exists(cp):
            try:
                z = np.load(cp)
                units = {k: float(z[k]) for k in ("udist", "umass", "utime") if k in z}
                return cls(t, z["time"], z["pos"], z["vel"], z["count"], int(z["n"]), units)
            except Exception:
                pass
        reader = get_reader(fmt)
        d0, slots, ids, real_ids = pick_elements(reader, dumps, t)
        r = t["radius_pc"] * PC_CM / d0.units.get("udist", PC_CM)  # [code units]
        D, k0 = len(dumps), t["dump"]
        gone = {+1: None, -1: None}  # direction -> first dump where the group is gone

        def one(i):
            if cancelled is not None and cancelled():
                raise Cancelled()
            d = reader.open(dumps[i])
            side = +1 if i >= k0 else -1
            if gone[side] is not None and (i - gone[side]) * side > 0:  # past its end: the time only
                return {"time": d.clock, "pos": np.zeros((0, 3)), "vel": None, "mass": np.zeros(0)}
            return read_members(d, t["layer"], slots, ids if real_ids else None)

        time, pos, vel, count = np.zeros(D), np.full((D, 3), np.nan), np.full((D, 3), np.nan), np.zeros(D, int)
        done = 0
        with ThreadPoolExecutor(max(int(threads), 1)) as ex:
            try:
                for chain in (range(k0, D), range(k0 - 1, -1, -1)):  # in order: each centre starts from the previous one
                    c, v, tt = np.asarray(t["center"], dtype=float), np.zeros(3), None
                    for i, m in zip(chain, ex.map(one, chain)):
                        time[i] = m["time"]
                        if c is not None:  # else gone in this direction: the times only
                            count[i] = len(m["pos"])
                            found = cls._centre(m, c if tt is None else c + v * (m["time"] - tt), r)  # from where it should be
                            if found is None:
                                c, gone[+1 if i >= k0 else -1] = None, i
                            else:
                                c, vel[i] = found
                                pos[i], tt = c, m["time"]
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
        return cls(t, time, pos, vel, count, len(slots), units)

    @staticmethod
    def _centre(m, start, r, iterations=20):
        """
        (centre, mean velocity (NaN without velocities)) of members m (read_members) around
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
